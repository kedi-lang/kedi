from __future__ import annotations

import threading
from concurrent.futures import CancelledError, Future, InvalidStateError
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Dict,
    Generator,
    Iterable,
    List,
    Mapping,
    Sequence,
    cast,
)

from pydantic import Field, TypeAdapter

from kedi.agent_adapter.tools.capture_results import ToolResults, procedure_name, recorded_tools
from kedi.agent_adapter.tools.scope import validate_required_tool_calls
from kedi.candidates import SpanCall, current_span_trace
from kedi.core.expressions import (
    CallExpr,
    ComputedExpr,
    Expression,
    InputExpr,
    OutputExpr,
    ReferenceExpr,
    ValueEnv,
    binding_reference,
)
from kedi.decisions import (
    DecisionInput,
    DecisionOutput,
    DecisionRecord,
    DecisionReference,
    DecisionSource,
    collect_decision_evidence,
    fingerprint_text,
    fingerprint_value,
    new_call_id,
    publish_decision_record,
)
from kedi.errors import KediExecutionError
from kedi.media import type_holds_media
from kedi.promise import KediPromise

if TYPE_CHECKING:
    from kedi.agent_adapter.request import AgentRunRequest, MediaAttachment, PromptDraft
    from kedi.agent_adapter.tools.specs import ToolSpec
    from kedi.agent_profile import AgentProfile
    from kedi.core.runtime import KediRuntime


_CLAIM_OUTPUT_DESCRIPTION = (
    "Whether the claim is established. Treat current context and relevant tool results as "
    "authoritative, including when they conflict with general knowledge; otherwise use reliable "
    "existing knowledge. False if contradicted or unknown."
)


@dataclass(frozen=True, slots=True)
class _PromptInputSnapshot:
    part: Any
    identity: DecisionInput


def _snapshot_prompt_input(
    name: str, value: Any, *, by_reference: bool = False
) -> _PromptInputSnapshot:
    """Render ``<name>`` (or attach ``<<name>>``) once, with its decision identity."""
    from kedi.lang.compiler.environment import substitution_value_and_text

    if by_reference:
        ref = binding_reference(name, value)
        # Referenced content is identified by content, not bytes: the attachment carries it.
        material: list[Any] = ["reference", [[item.kind, *item.content_key] for item in ref.items]]
        if ref.layout is not None:
            # Media inside a value: the value's JSON, with path placeholders, is content too.
            material.append(["layout", ref.layout.skeleton])
        fingerprint = fingerprint_value(material)
        return _PromptInputSnapshot(
            part=ref,
            identity=DecisionInput(name=name, fingerprint=fingerprint, supported=True),
        )
    model_value, text = substitution_value_and_text(value, name)
    fingerprint = fingerprint_value(model_value)
    return _PromptInputSnapshot(
        part=text,
        identity=DecisionInput(
            name=name,
            fingerprint=fingerprint,
            supported=fingerprint is not None,
        ),
    )


def _prompt_fingerprint(prompt: PromptDraft) -> str:
    if not prompt.media:
        return fingerprint_text(prompt.content)
    from kedi.agent_adapter.request.media import media_digest_material

    fingerprint = fingerprint_value(
        {"content": prompt.content, "media": media_digest_material(prompt.media)}
    )
    assert fingerprint is not None
    return fingerprint


def _prepare_attachments(
    self: KediRuntime,
    attachments: tuple[MediaAttachment, ...],
    *,
    profile: Any,
    adapter: Any,
    tools: Sequence[ToolSpec],
) -> tuple[MediaAttachment, ...]:
    """Load URL text documents and decide how values stored as artifacts are sent.

    Referenced content is never converted to an artifact by its size: the program chose to
    attach it. A value that already is an artifact goes as its reference when the model can
    read artifacts, and as its content otherwise.
    """
    if not attachments:
        return attachments
    from dataclasses import replace

    from kedi.agent_adapter.request.media import load_text_documents
    from kedi.lang.compiler.environment import native_value
    from kedi.media import MediaError, reference

    attachments = load_text_documents(attachments)
    if not any(item.stored is not None for item in attachments):
        return attachments
    readable = profile.artifacts is not None and self._artifact_contract_needed(
        profile, adapter, has_tools=bool(tools)
    )
    prepared = []
    for attachment in attachments:
        stored = attachment.stored
        if stored is not None and readable:
            attachment = replace(attachment, artifact_ref=stored.as_ref().model_dump(mode="json"))
        elif stored is not None:
            opened = reference(native_value(stored), binding=attachment.name)
            if opened.layout is not None:
                raise MediaError(
                    f"{attachment.name}: a stored value holding media cannot be opened for a call "
                    "without artifact tools; reference its media directly"
                )
            (media,) = opened.items
            attachment = replace(attachment, media=media, stored=None)
        prepared.append(attachment)
    return tuple(prepared)


def _media_namer(state: Any) -> Any:
    """The conversation's media namer, so names stay unique across its requests."""

    return None if state is None else state.media_namer


def _may_name_media(
    output_types: Iterable[Any], attachments: Sequence[Any], tools: Sequence[Any], profile: Any
) -> bool:
    """Whether the model may name media: its output or a tool's parameters take media, and an
    attachment, a tool or an MCP server could give some."""

    from kedi.agent_adapter.request.media import tools_may_return_media, tools_take_media

    takes = any(type_holds_media(output_type) for output_type in output_types)
    return (takes or tools_take_media(tools)) and (
        bool(attachments) or tools_may_return_media(tools) or bool(profile.mcp_servers)
    )


def _media_output_instruction() -> Any:
    """How a model gives media in its answer: by the name its request gives them."""

    from kedi.agent_adapter.request import InstructionPart
    from kedi.agent_adapter.request.prompts import MEDIA_OUTPUT_INSTRUCTION

    return InstructionPart(
        identity="media_output.instructions",
        source="runtime",
        content=f"<MediaOutputInstructions>\n{MEDIA_OUTPUT_INSTRUCTION}\n</MediaOutputInstructions>",
    )


def _lower(
    self: KediRuntime,
    adapter: Any,
    request: AgentRunRequest,
    *,
    direct: bool,
    profile: Any,
    tools: Sequence[Any] = (),
    stream: Any = None,
    captures: Mapping[str, tuple[str, ...]] | None = None,
) -> Any:
    """Send ``request``: one direct request (``> adapter:``), or an agent run (``> agent:``)."""
    from kedi.agent_adapter.direct import lower_direct_request_sync
    from kedi.agent_adapter.request import SubmittedOutput, lower_request_sync

    if not direct:
        judges = _output_judges(profile)
        if not judges:
            return lower_request_sync(adapter, request)
        from kedi.agent_profile.guards import enforce_output_guards, output_verdicts

        # The adapter's corrections and this final check judge one output once.
        with output_verdicts():
            result = lower_request_sync(adapter, request)
            output = request.output
            enforce_output_guards(
                judges,
                output.fields.values() if isinstance(output, SubmittedOutput) else result,
            )
        return result
    return lower_direct_request_sync(
        adapter,
        request,
        tools=tools,
        retries=profile.retries or 0,
        stream=stream,
        captures=captures,
    )


def _output_judges(profile: Any) -> tuple[Any, ...]:
    """The judges guarding the output of an agent run under ``profile``."""

    guards = getattr(profile, "guards", None)
    return () if guards is None else guards.output


def _refuse_unguardable_output(profile: Any, *, streamed: bool, media: str | None) -> None:
    """An output guard reads the whole output before the program does: a stream publishes it
    as the model writes, and a judge reads no speech or image."""

    judges = _output_judges(profile)
    if not judges:
        return
    if streamed:
        raise KediExecutionError(
            f"guard {judges[0].name} cannot hold a Stream capture: the stream publishes the "
            "output before the guard reads it"
        )
    if media is not None:
        raise KediExecutionError(
            f"guard {judges[0].name} cannot hold an {media} output: a judge reads text and data"
        )


def _check_capture_tools(procedures: Mapping[str, tuple[str, ...]], tools: Sequence[Any]) -> None:
    """A capture's procedure must be offered with ``> use:`` in its scope (``K-CAPTURE-TOOL``)."""

    offered = {procedure_name(tool) for tool in tools}
    for field, names in procedures.items():
        missing = [name for name in names if name not in offered]
        if missing:
            raise KediExecutionError(
                f"[{field} {' | '.join('@' + name for name in names)}] needs "
                f"{', '.join('> use: ' + name for name in missing)} in its scope: > use: offers "
                "the tool to the model, and @ says where its result goes (K-CAPTURE-TOOL)"
            )


def _captures_section(procedures: Mapping[str, tuple[str, ...]], *, direct: bool) -> str | None:
    if not procedures:
        return None
    fields = "; ".join(f"{field} ({' or '.join(names)})" for field, names in procedures.items())
    if direct:
        return (
            "Fields a tool fills: write that tool's arguments in the field; the program calls the "
            f"tool after your answer and the field holds its result: {fields}."
        )
    return (
        "Fields a tool fills, not you: call the tool, and the field holds the result of its last "
        f"call: {fields}."
    )


def _direct_instruction_parts(profile: Any) -> tuple[Any, ...]:
    """Direct mode sends the program's own instructions only: no tool, artifact or skill
    contract, since it has none of those."""
    from kedi.agent_adapter.request import InstructionPart

    system = getattr(profile, "system", None)
    if not system:
        return ()
    return (InstructionPart(identity="profile.instructions", source="profile", content=system),)


def _submits_outputs(profile: Any) -> bool:
    """Whether typed captures in this scope are filled by CodeMode code (``submit_outputs``)."""

    codemode = profile.codemode
    return codemode is not None and codemode.enabled and codemode.submit_outputs


class _SubmittedCall:
    """One submit-mode call: a fresh set of fields per attempt and, in the parallel engine, a
    promise per field that resolves when code submits it."""

    def __init__(self, fields: Dict[str, Any], *, parallel: bool) -> None:
        self.fields = fields
        self.futures: Dict[str, Future[Any]] | None = (
            {name: Future() for name in fields} if parallel else None
        )
        self.attempt: Any = None

    def start_attempt(self, conversation_state: Any, profile: Any, artifacts: Any) -> Any:
        """Fresh fields for an attempt. With ``> history: enabled`` (a conversation), each
        accepted field also gets its history record, under the scope's artifact policy. With
        artifacts enabled, code may submit a field by an artifact of ``artifacts``."""

        from functools import partial

        from kedi.agent_adapter.codemode.submissions import SubmittedFields, submission_record

        policy = profile.artifacts
        enabled = policy is not None and policy.resolved().enabled
        self.attempt = SubmittedFields(
            self.fields,
            on_accept=self._accept if self.futures is not None else None,
            record=(
                None
                if conversation_state is None
                else partial(submission_record, manager=artifacts, policy=policy)
            ),
            artifacts=artifacts if enabled else None,
        )
        return self.attempt

    @contextmanager
    def no_rerun_after_acceptance(self) -> Generator[None, None, None]:
        """After a field was accepted, a failure Kedi would retry fails the call instead: work
        on that field may have started."""

        from kedi.agent_adapter.codemode.submissions import SubmittedOutputsInterrupted
        from kedi.engine import RetryPolicy

        try:
            yield
        except Exception as exc:
            accepted = self.attempt.accepted()
            if not accepted or not RetryPolicy().is_retryable(exc):
                raise
            raise SubmittedOutputsInterrupted(
                f"The call failed after code submitted {', '.join(accepted)}: {exc}"
            ) from exc

    def views(self, job: Future[Any]) -> Dict[str, KediPromise]:
        assert self.futures is not None
        job.add_done_callback(self._settle)
        return {name: KediPromise(future, name) for name, future in self.futures.items()}

    def _accept(self, name: str, value: Any) -> None:
        assert self.futures is not None
        _settle_future(self.futures[name], {name: value})

    def _settle(self, job: Future[Any]) -> None:
        """Resolve the fields code never submitted (optional ones) or fail the unresolved."""

        assert self.futures is not None
        _settle_fields(self.futures, job)


def _settle_fields(futures: Dict[str, Future[Any]], job: Future[Any]) -> None:
    """Resolve each field's promise that has not resolved yet with the call's value, or fail it
    with the call's error."""

    try:
        error = job.exception()
    except CancelledError as cancelled:
        error = cancelled
    for name, future in futures.items():
        if error is not None:
            _settle_future(future, error=error)
        else:
            _settle_future(future, {name: job.result()[name]})


class _EarlyFields:
    """``early_fields: enabled``: a template's fields that resolve as soon as their values close.

    Each field gets a promise of its own. A field resolves when its JSON value has closed in
    the model's output and validates, converted as the call's value converts it; the rest
    resolve, or fail, when the call ends. The first settlement of a field wins: the call's value
    keeps it, also after an output correction.
    """

    def __init__(self, rt: KediRuntime, fields: Dict[str, Any], explicit: set[str]) -> None:
        self.fields = {
            key: (key, _FieldValue(rt, kind, key in explicit)) for key, kind in fields.items()
        }
        self.futures: Dict[str, Future[Any]] = {key: Future() for key in fields}

    def resolve(self, name: str, value: Any) -> None:
        # The adapter reports a field from its event loop. Resolving the promise runs its
        # done-callbacks, which may run user Python or wait for Kedi work, so it happens on a
        # thread of its own, never on the loop (docs/EVENT_LOOPS.md, invariant 2).
        threading.Thread(
            target=_settle_future,
            args=(self.futures[name], {name: value}),
            name=f"kedi-early-field-{name}",
            daemon=True,
        ).start()

    def views(self, job: Future[Any]) -> Dict[str, KediPromise]:
        job.add_done_callback(lambda done: _settle_fields(self.futures, done))
        return {name: KediPromise(future, name) for name, future in self.futures.items()}


def _early_fields(
    rt: KediRuntime,
    profile: Any,
    adapter: Any,
    fields: Dict[str, Any],
    explicit: set[str],
    *,
    parallel: bool,
    conversation: bool,
    submitted: bool,
) -> _EarlyFields | None:
    """The fields of a template that resolve early, when ``early_fields: enabled`` asks for it
    and it can help: in the parallel engine, outside a conversation, with fields the model
    writes itself, on an adapter that streams them. Otherwise ``None``: the call is exactly what
    it is without the setting."""

    from kedi.agent_profile.settings import early_fields_enabled
    from kedi.streams import streams

    if not (early_fields_enabled(profile.settings) and parallel and fields):
        return None
    # An output guard reads the whole output before any of its fields resolves.
    if conversation or submitted or _output_judges(profile) or not streams(adapter, "fields"):
        return None
    return _EarlyFields(rt, fields, explicit)


class _FieldValue:
    """A template field's value from its JSON, converted as the call's value converts it."""

    def __init__(self, rt: KediRuntime, kind: Any, explicit: bool) -> None:
        self._rt = rt
        self._adapter = TypeAdapter(kind)
        self._kind = kind
        self._explicit = explicit

    def validate_python(self, raw: Any) -> Any:
        value = self._adapter.validate_python(raw)
        return self._rt._validate_adapter_output(value, self._kind, explicit_type=self._explicit)


def _settle_future(
    future: Future[Any], value: Any = None, *, error: BaseException | None = None
) -> None:
    # An accept can race the job's end (a cancelled script's submission still finishing).
    try:
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(value)
    except InvalidStateError:
        pass


_INLINE_REQUESTS: ContextVar[bool] = ContextVar("kedi_inline_requests", default=False)


@contextmanager
def inline_requests() -> Generator[None, None, None]:
    """Run this context's model calls on the calling thread, not as engine jobs.

    A caller that waits for its result at once (a judge) gains nothing from the engine, and on
    a thread outside it (a hook handler under an agent run that holds an engine worker) a queued
    job can wait behind workers that are waiting for it.
    """

    token = _INLINE_REQUESTS.set(True)
    try:
        yield
    finally:
        _INLINE_REQUESTS.reset(token)


def _runs_in_parallel(self: KediRuntime) -> bool:
    return bool(getattr(self._engine, "parallel", False)) and not _INLINE_REQUESTS.get()


def _template_profile(runtime: KediRuntime) -> AgentProfile:
    from kedi.agent_profile import current_block_agent_profile
    from kedi.agent_profile.directives import model_profile

    profile = current_block_agent_profile().frozen_copy()
    trace = current_span_trace()
    if trace and trace.model:
        profile = profile.merge(model_profile(runtime, trace.model))
    return profile


@contextmanager
def _trace_call(prompt: PromptDraft) -> Generator[SpanCall | None, None, None]:
    trace = current_span_trace()
    if trace is None:
        yield None
        return
    from kedi.agent_adapter.request.media import media_summaries

    call = SpanCall(prompt.content, media_summaries(prompt.media))
    trace.calls.append(call)
    try:
        yield call
    except Exception as exc:
        call.error = str(exc)
        raise


def _invoke_text_parts(
    self: KediRuntime,
    parts: Sequence[Any],
    deps: Sequence[Any],
    env: ValueEnv,
    *,
    capture_key: str | None,
    output_type: Any | None = None,
    binding_contract: Any | None = None,
    attaches: bool = False,
    capture_tools: tuple[str, ...] = (),
) -> Dict[str, Any]:
    """Run a raw prompt: a text ``invoke``, or a typed ``produce`` when ``output_type`` is set.

    ``attaches`` tells whether the prompt references values (``<<x>>``). ``capture_tools``
    (`[x @tool] << ...`) makes the capture hold the result of a call of one of those tools: in
    direct mode the answer is the call, in agent mode the agent's last call of it.
    """
    if capture_key is not None:
        from kedi.lang.compiler.environment import assert_not_cli_args_identifier

        assert_not_cli_args_identifier(capture_key)
    parallel = _runs_in_parallel(self)

    block_profile = _template_profile(self)
    adapter = self._concrete_adapter(self._resolve_adapter(block_profile))
    direct = self.call_mode(block_profile, adapter) == "direct"
    if direct:
        self._check_direct(block_profile, adapter)
    captured_tool_specs = (
        self._direct_tool_specs(block_profile)
        if direct
        else self._resolve_agent_tool_specs(block_profile, adapter)
    )
    captures = {capture_key: capture_tools} if capture_key is not None and capture_tools else {}
    _check_capture_tools(captures, captured_tool_specs)
    self._assert_profile_override_supported(block_profile, adapter)
    from kedi.streams import (
        FieldSink,
        KediStream,
        StreamBuffer,
        capture_stream_kind,
        publish_stream,
        require_stream_capability,
        stream_chunk_type,
    )

    # ``[x: Stream[Commentary]] <<`` and ``[x: Stream[str]] <<`` are text calls whose commentary,
    # or raw text, streams before their value; ``[x: Stream[Audio]] <<`` is a speech call whose
    # audio streams while the model speaks; ``[x: Stream[Report]] <<`` is a typed call whose
    # fields stream as they finish.
    stream_kind = capture_stream_kind(output_type)
    stream = StreamBuffer() if stream_kind is not None else None
    submit_outputs = _submits_outputs(block_profile)
    if stream_kind == "commentary" and direct:
        raise ValueError(
            "A Stream[Commentary] capture streams an agent's commentary, and this call runs in "
            "direct mode (one request). Select agent mode with > agent: pydantic, or "
            "> agent: langchain"
        )
    if stream_kind is not None:
        if submit_outputs:
            raise ValueError(
                "A Stream capture cannot run where CodeMode submit_outputs is enabled: code "
                "submits typed values, while a stream publishes text as the model writes it"
            )
        chunk = stream_chunk_type(output_type)
        require_stream_capability(adapter, stream_kind, chunk)
        output_type = chunk if stream_kind in ("audio", "fields") else None
    from kedi.agent_adapter.request.media import (
        NamedAudio,
        output_media_kind,
        require_audio_to_name,
        require_media_output,
        tools_return,
    )
    from kedi.agent_adapter.telemetry import speech_runs_natively

    output_media = output_media_kind(output_type)
    # A speech request sends text only and takes no tools. With attachments, or a tool that
    # returns audio, ``[x: Audio] <<`` has the model name an audio of its request instead.
    names_audio = output_media == "audio" and (
        attaches or tools_return(captured_tool_specs, "audio")
    )
    if names_audio:
        if stream_kind == "audio":
            raise ValueError(
                "A Stream[Audio] capture streams the speech a model produces. With attachments, "
                "or a tool that returns audio, this call has the model name an audio instead, "
                "which does not stream: capture it as [x: Audio]"
            )
        output_type, output_media = NamedAudio, None
    if submit_outputs and (output_media is not None or names_audio):
        raise ValueError(
            "A speech or image capture cannot run where CodeMode submit_outputs is enabled: "
            "the model produces that media itself, so code has nothing to submit"
        )
    if not direct:
        _refuse_unguardable_output(
            block_profile, streamed=stream_kind is not None, media=output_media
        )
    # ``[x: T] << ...``: code submits ``x``, as for a template's field.
    submitted = (
        _SubmittedCall({capture_key: output_type}, parallel=parallel)
        if submit_outputs and output_type is not None and capture_key is not None
        else None
    )
    # Speech stays outside the conversation: it neither reads nor records history, so a later
    # text turn never replays an audio-only reply.
    conversation_state, conversation_ticket, lane_identity = (
        (None, None, None)
        if output_media == "audio"
        else self._reserve_conversation_turn(block_profile, adapter, captured_tool_specs)
    )

    def _call_invoke() -> Any:
        resolved_parts = [p.resolve() if isinstance(p, KediPromise) else p for p in parts]

        from kedi.agent_adapter.meta import SupportsProfileOverride
        from kedi.agent_adapter.request import (
            RawPromptBuilder,
            SubmittedOutput,
            TextOutput,
            TypedOutput,
            compose_prompt,
        )
        from kedi.agent_adapter.tools.specs import SupportsToolRegistration

        prompt, media = compose_prompt(resolved_parts, namer=_media_namer(conversation_state))
        submissions = (
            submitted.start_attempt(conversation_state, block_profile, self.artifacts)
            if submitted is not None
            else None
        )
        if submissions is not None:
            prompt = f"{prompt}\n\n{submissions.prompt_section()}"

        profile = block_profile
        if direct and output_media is not None and profile.retries is None:
            # Speech and drawn images take the adapter's path, and in direct mode it retries
            # only what `> retries:` asks for, as any direct call does: none by default.
            profile = replace(profile, retries=0)
        override_ctx = nullcontext()
        if isinstance(adapter, SupportsProfileOverride):
            override_ctx = adapter.profile_override(profile)

        tool_adapter: Any = None
        tool_ctx: Any = nullcontext()
        if isinstance(adapter, SupportsToolRegistration):
            tool_adapter = adapter
            tool_ctx = tool_adapter.tool_scope()
        # An agent-mode `@` capture holds its tool's last result in this call.
        calls = ToolResults()
        call_tools = (
            captured_tool_specs
            if direct or not captures
            else recorded_tools(captured_tool_specs, captures, calls)
        )

        # Speech and drawn images come from the model's own media output in either mode, so
        # they keep the adapter's path, with no tools.
        lowered_directly = direct and output_media is None
        with tool_ctx:
            if tool_adapter is not None and not direct:
                for spec in call_tools:
                    tool_adapter.register_tool(spec)
            instruction_parts = (
                _direct_instruction_parts(profile)
                if direct
                else self._agent_instruction_parts(profile, adapter)
            )

            def send(request: AgentRunRequest) -> Any:
                return _lower(
                    self,
                    adapter,
                    request,
                    direct=lowered_directly,
                    profile=profile,
                    tools=call_tools,
                    # A direct request publishes a Stream[str]'s text, or a Stream[Report]'s
                    # fields, itself.
                    stream=stream if stream_kind == "text" else field_sink,
                    captures=captures,
                )

            def invoke_request(request: AgentRunRequest) -> str:
                return str(send(request))

            def capture_request(request: AgentRunRequest) -> Any:
                assert capture_key is not None
                bound = send(request)
                if direct:
                    return bound[capture_key]
                # A missing tool ends the call with the same error on every adapter.
                validate_required_tool_calls()
                return calls.result(capture_tools)

            # Set once the stream is published, below: the sink of a Stream[Report] call.
            field_sink: FieldSink | None = None

            def produce_request(request: AgentRunRequest) -> Any:
                # A capture is the program's value, never an artifact: artifacts are what an
                # agent session creates for its own tool results.
                value = self._validate_adapter_output(
                    send(request), output_type, explicit_type=True
                )
                # A Stream[Report]'s value keeps every field as it streamed.
                return value if field_sink is None else field_sink.settle(value)

            def submitted_request(request: AgentRunRequest) -> Any:
                assert submissions is not None and capture_key is not None
                _lower(self, adapter, request, direct=False, profile=profile)
                return submissions.values()[capture_key]

            attachments = _prepare_attachments(
                self, media, profile=profile, adapter=adapter, tools=captured_tool_specs
            )
            if output_media is not None:
                require_media_output(adapter, output_media, attachments)
            if names_audio:
                require_audio_to_name(attachments, tools=captured_tool_specs)
            if output_media == "audio":
                # Speech runs without tools, so only the program's own instructions apply.
                instruction_parts = tuple(
                    part for part in instruction_parts if part.source == "profile"
                )
            elif _may_name_media((output_type,), attachments, captured_tool_specs, profile):
                instruction_parts = (*instruction_parts, _media_output_instruction())
            streaming = (
                nullcontext()
                if stream is None or stream_kind is None
                else publish_stream(stream, stream_kind, output_type)
            )
            draft = RawPromptBuilder(content=prompt).build().with_media(attachments)
            with (
                _trace_call(draft) as call,
                override_ctx,
                streaming as sink,
                nullcontext() if submitted is None else submitted.no_rerun_after_acceptance(),
            ):
                field_sink = sink if isinstance(sink, FieldSink) else None
                response = self._run_conversation_call(
                    adapter,
                    draft,
                    capture_request
                    if captures
                    else invoke_request
                    if output_type is None
                    else produce_request
                    if submissions is None
                    else submitted_request,
                    instructions=instruction_parts,
                    direct=lowered_directly,
                    # Speech may run outside the adapter's framework; Kedi then traces it.
                    native=output_media != "audio"
                    or speech_runs_natively(adapter, streamed=stream_kind == "audio"),
                    tools=call_tools,
                    profile=profile,
                    call_kind="invoke" if output_type is None else "produce",
                    output=(
                        TextOutput()
                        if output_type is None
                        else TypedOutput(output_type=output_type)
                        if submissions is None
                        else SubmittedOutput(fields=submissions)
                    ),
                    conversation_state=conversation_state,
                    conversation_ticket=conversation_ticket,
                    lane_identity=lane_identity,
                    retain_failed_turn=parallel,
                )
                if call is not None:
                    call.output = response
                return response

    if not parallel:
        try:
            response = _call_invoke()
        except BaseException:
            self._cancel_conversation_turn(conversation_state, conversation_ticket)
            raise
        if capture_key is None:
            return {}
        if stream is not None and stream_kind is not None:
            # Inline, the call has ended: its chunks replay to every reader.
            ended: Future[Any] = Future()
            ended.set_result({capture_key: response})
            response = KediStream(ended, capture_key, stream, stream_kind)
        _declare_capture(env, capture_key, response, binding_contract)
        return {capture_key: response}

    from kedi.lang.compiler.environment import snapshot_visible_values

    env_snapshot = snapshot_visible_values(env)
    # The job may run on another thread or in the program's final drain, outside this statement.
    frames = self.current_trace_frames()

    def _job() -> Dict[str, Any]:
        token = self._current_env.set(env_snapshot)
        try:
            response = _call_invoke()
            return {capture_key: response} if capture_key is not None else {}
        except KediExecutionError as exc:
            if not exc.frames:
                exc.frames = frames
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.build_execution_error(exc) from None
        finally:
            self._current_env.reset(token)

    try:
        future = self._engine.schedule(deps, _job)
    except BaseException:
        self._cancel_conversation_turn(conversation_state, conversation_ticket)
        raise
    future.add_done_callback(
        lambda completed: self._retire_conversation_turn_after_failed_future(
            conversation_state,
            conversation_ticket,
            completed,
        )
    )
    self._register_outstanding(future)
    if capture_key is None:
        return {}
    view = (
        KediStream(future, capture_key, stream, stream_kind)
        if stream is not None and stream_kind is not None
        else submitted.views(future)[capture_key]
        if submitted is not None
        else KediPromise(future, capture_key)
    )
    _declare_capture(env, capture_key, view, binding_contract)
    return {capture_key: view}


def _declare_capture(env: ValueEnv, key: str, value: Any, contract: Any | None) -> None:
    """Bind a raw invoke capture; a typed capture keeps its contract for later ``:=``."""
    from kedi.lang.compiler.environment import BindingMetadata, ScopeFrame

    if contract is not None and isinstance(env, ScopeFrame):
        env.declare(key, value, BindingMetadata(type_contract=contract))
    else:
        env[key] = value


def _evaluate_claim(self: KediRuntime, claim: str | Sequence[Any]) -> bool:
    """Classify a rendered control-flow claim through the active agent lane.

    ``claim`` is the rendered text, or its parts when the claim references values.
    """
    from kedi.agent_adapter.meta import SupportsProfileOverride
    from kedi.agent_adapter.tools.specs import SupportsToolRegistration
    from kedi.agent_profile import current_block_agent_profile

    profile = current_block_agent_profile().frozen_copy()
    adapter = self._concrete_adapter(self._resolve_adapter(profile))
    direct = self.call_mode(profile, adapter) == "direct"
    if direct:
        self._check_direct(profile, adapter)
    # A claim offers no tools in direct mode: its answer is a bool.
    captured_tool_specs = () if direct else self._resolve_agent_tool_specs(profile, adapter)
    self._assert_profile_override_supported(profile, adapter)
    from kedi.agent_adapter.request import (
        CLAIM_INSTRUCTION,
        ClaimPromptBuilder,
        InstructionPart,
        TypedOutput,
        compose_prompt,
    )

    claim_text, media = (
        (claim, ())
        if isinstance(claim, str)
        else compose_prompt(
            claim, namer=_media_namer(self._conversation_state_for_profile(profile))
        )
    )
    question = ClaimPromptBuilder(claim=claim_text).build()

    override_ctx = nullcontext()
    if isinstance(adapter, SupportsProfileOverride):
        override_ctx = adapter.profile_override(profile)

    tool_adapter: Any = None
    tool_ctx: Any = nullcontext()
    if isinstance(adapter, SupportsToolRegistration):
        tool_adapter = adapter
        tool_ctx = tool_adapter.tool_scope()

    with tool_ctx:
        if tool_adapter is not None and not direct:
            for spec in captured_tool_specs:
                tool_adapter.register_tool(spec)
        question = question.with_media(
            _prepare_attachments(
                self, media, profile=profile, adapter=adapter, tools=captured_tool_specs
            )
        )
        conversation_state, conversation_ticket, lane_identity = self._reserve_conversation_turn(
            profile, adapter, captured_tool_specs
        )
        try:
            instruction_parts = (
                *(
                    _direct_instruction_parts(profile)
                    if direct
                    else self._agent_instruction_parts(profile, adapter)
                ),
                InstructionPart(
                    identity="runtime.claim",
                    source="runtime",
                    content=CLAIM_INSTRUCTION,
                ),
            )
            claim_output_type = cast(
                type[Any],
                Annotated[bool, Field(description=_CLAIM_OUTPUT_DESCRIPTION)],
            )

            def produce_claim(request: AgentRunRequest) -> bool:
                # A claim offers no tools in direct mode: its answer is a bool.
                result = _lower(self, adapter, request, direct=direct, profile=profile)
                if type(result) is not bool:
                    raise TypeError(
                        "Kedi template condition must return an exact bool; "
                        f"received {type(result).__name__}"
                    )
                return result

            with override_ctx:
                return self._run_conversation_call(
                    adapter,
                    question,
                    produce_claim,
                    instructions=instruction_parts,
                    direct=direct,
                    tools=captured_tool_specs,
                    profile=profile,
                    call_kind="produce",
                    output=TypedOutput(output_type=claim_output_type),
                    conversation_state=conversation_state,
                    conversation_ticket=conversation_ticket,
                    lane_identity=lane_identity,
                )
        except BaseException:
            self._cancel_conversation_turn(conversation_state, conversation_ticket)
            raise


def _kedi_run(
    self: KediRuntime, expressions: Sequence[Expression], env: ValueEnv
) -> Dict[str, Any]:
    NotFound = object()
    # Prompt parts may include unresolved promises (dependency edges); collect their Futures
    # so the produce job is scheduled only after they resolve.
    parts: List[Any] = []
    outputs: List[OutputExpr] = []
    deps: List[Any] = []
    input_snapshots: list[_PromptInputSnapshot | KediPromise] = []
    inputs_complete = True
    for expr in expressions:
        key = expr.key if isinstance(expr, (InputExpr, ReferenceExpr)) else None
        if key is not None:
            by_reference = isinstance(expr, ReferenceExpr)
            value = self._lookup_value(key, env)
            if isinstance(value, KediPromise):
                captured = value.map(
                    lambda item, key=key, by_reference=by_reference: _snapshot_prompt_input(
                        key, item, by_reference=by_reference
                    )
                )
                text = captured.map(lambda item: item.part)
                input_snapshots.append(captured)
            else:
                captured = _snapshot_prompt_input(key, value, by_reference=by_reference)
                text = captured.part
                input_snapshots.append(captured)
            out = None
        else:
            text, out = self._evaluate_expression(expr, env)
            if isinstance(expr, (CallExpr, ComputedExpr, ReferenceExpr)):
                inputs_complete = False
        if out is not None:
            outputs.append(out)
        if text is not None:
            parts.append(text)
            if isinstance(text, KediPromise):
                deps.append(text._future)

    required = [out.key for out in outputs]
    if required:
        from kedi.lang.compiler.environment import assert_not_cli_args_identifier

        for key in required:
            assert_not_cli_args_identifier(key)

    if not required:
        if not parts:
            return {}
        return self._invoke_text_parts(parts, deps, env, capture_key=None)

    # Build output schema mapping (default to str when unspecified). An `@` capture holds its
    # tool's result, whatever its type.
    typed_fields: Dict[str, Any] = {
        out.key: Any if out.tools else (out.pytype if out.pytype is not None else str)
        for out in outputs
    }
    capture_procedures = {out.key: out.tools for out in outputs if out.tools}
    explicit_typed_fields = {out.key for out in outputs if out.pytype is not None}
    binding_contracts = {out.key: out.binding_contract for out in outputs}
    record_future: Future[DecisionRecord | None] = Future()
    call_id = new_call_id()
    frames = self.current_trace_frames()
    span = frames[-1].span if frames else None
    decision_source = DecisionSource(
        path=None if span is None else span.source_path,
        line=None if span is None else span.start_line,
        column=None if span is None else span.start_col,
    )

    def declare_output(key: str, value: Any) -> None:
        from kedi.lang.compiler.environment import BindingMetadata, ScopeFrame

        if isinstance(env, ScopeFrame):
            env.declare(
                key,
                value,
                BindingMetadata(
                    type_contract=binding_contracts[key],
                    decision=DecisionReference(record_future, (key,)),
                ),
            )
        else:
            env[key] = value

    parallel = _runs_in_parallel(self)

    # Resolve tool specs NOW, on the main thread, while the lexical scope is correct. A
    # deferred job runs after the defining scope (e.g. a nested-procedure tool) has exited, so
    # re-resolving by name from rt._procedures then would bind the wrong procedure. Building
    # the spec here captures the compiled procedure fn for both registration AND invocation.
    block_profile = _template_profile(self)
    adapter = self._concrete_adapter(self._resolve_adapter(block_profile))
    direct = self.call_mode(block_profile, adapter) == "direct"
    if direct:
        self._check_direct(block_profile, adapter)
    captured_tool_specs = (
        self._direct_tool_specs(block_profile)
        if direct
        else self._resolve_agent_tool_specs(block_profile, adapter)
    )
    _check_capture_tools(capture_procedures, captured_tool_specs)
    # In agent mode the model writes the other fields; the tools' calls fill the captures.
    asked_fields = (
        typed_fields
        if direct
        else {key: kind for key, kind in typed_fields.items() if key not in capture_procedures}
    )
    # Validate the profile override on the main thread too, so it raises synchronously at the
    # call site in BOTH engines — symmetric with the tool guard above, instead of surfacing late
    # at drain (wrapped, differently typed) when _produce runs on a parallel worker.
    self._assert_profile_override_supported(block_profile, adapter)
    # Code submits the fields the model writes; an agent-mode `@` capture comes from the call.
    submitted = (
        _SubmittedCall(asked_fields, parallel=parallel)
        if asked_fields and _submits_outputs(block_profile)
        else None
    )
    conversation_state, conversation_ticket, lane_identity = self._reserve_conversation_turn(
        block_profile, adapter, captured_tool_specs
    )
    from kedi.agent_adapter.request.media import output_media_kind
    from kedi.streams import FieldSink, StreamBuffer, publish_stream

    early = _early_fields(
        self,
        block_profile,
        adapter,
        # Only the fields the model writes: an `@` capture holds its call's result, and media
        # the model names converts with the whole answer.
        {
            key: kind
            for key, kind in asked_fields.items()
            if key not in capture_procedures and output_media_kind(kind) is None
        },
        explicit_typed_fields,
        parallel=parallel,
        # In a conversation the next turn waits for this one anyway.
        conversation=conversation_state is not None,
        submitted=submitted is not None,
    )

    def _produce() -> Dict[str, Any]:
        # Resolve any promise prompt parts (already complete by the time this job runs in the
        # parallel engine; concrete already in sequential), then build the prompt + call the
        # model + validate — all inside the captured context so profile/tools are correct.
        resolved_parts = [p.resolve() if isinstance(p, KediPromise) else p for p in parts]
        resolved_inputs = [
            item.resolve() if isinstance(item, KediPromise) else item for item in input_snapshots
        ]

        from kedi.agent_adapter.meta import SupportsProfileOverride, SupportsTemplatePromptMode
        from kedi.agent_adapter.output_schema import output_value
        from kedi.agent_adapter.request import (
            KediTemplatePromptBuilder,
            SchemaOutput,
            SubmittedOutput,
            TextOutput,
            compose_prompt,
        )
        from kedi.agent_adapter.tools.specs import SupportsToolRegistration

        # Support was already validated synchronously on the main thread
        # (_assert_profile_override_supported); here we only enter the override scope.
        profile = block_profile
        override_ctx = nullcontext()
        if isinstance(adapter, SupportsProfileOverride):
            override_ctx = adapter.profile_override(profile)

        # Every tool-capable model call gets its own scope, including calls with no Kedi
        # tools. This prevents a nested model call from inheriting its caller's registrations.
        tool_adapter: Any = None
        tool_ctx: Any = nullcontext()
        if isinstance(adapter, SupportsToolRegistration):
            tool_adapter = adapter
            tool_ctx = tool_adapter.tool_scope()

        captured_evidence: list[Any] = []
        # An agent-mode `@` capture holds the last result of its tool in this call: the call
        # offers its captured tools with functions that note their results.
        calls = ToolResults()
        call_tools = (
            captured_tool_specs
            if direct or not capture_procedures
            else recorded_tools(captured_tool_specs, capture_procedures, calls)
        )
        submissions = (
            submitted.start_attempt(conversation_state, block_profile, self.artifacts)
            if submitted is not None
            else None
        )
        # Set once the fields stream, below: where an early field settles (``early_fields``).
        early_sink: FieldSink | None = None

        def produce_and_validate(request: AgentRunRequest) -> Dict[str, Any]:
            with collect_decision_evidence() as evidence:
                result = _lower(
                    self,
                    adapter,
                    request,
                    direct=direct,
                    profile=profile,
                    tools=call_tools,
                    stream=early_sink,
                    captures=capture_procedures,
                )
            captured_evidence.extend(evidence)
            if not direct and capture_procedures:
                validate_required_tool_calls()
            captured = (
                {}
                if direct
                else {key: calls.result(names) for key, names in capture_procedures.items()}
            )
            if submissions is not None:
                # What code submitted, validated as each field was accepted.
                return {**submissions.values(), **captured}
            if captured:
                result = {
                    **{key: output_value(result, key, NotFound) for key in asked_fields},
                    **captured,
                }
            out_map: Dict[str, Any] = {}
            for key in required:
                value = output_value(result, key, NotFound)
                if value is NotFound:
                    raise ValueError(f"LLM did not return required key: {key}")
                # Captures are the program's values, never artifacts (see produce_request).
                out_map[key] = self._validate_adapter_output(
                    value,
                    typed_fields[key],
                    explicit_type=key in explicit_typed_fields,
                )
            if early_sink is not None:
                # A field that resolved early keeps that value, also after a correction.
                out_map.update(early_sink.streamed())
            return out_map

        with tool_ctx:
            if tool_adapter is not None and not direct:
                for spec in call_tools:
                    tool_adapter.register_tool(spec)
            template, media = compose_prompt(resolved_parts, namer=_media_namer(conversation_state))
            prompt_builder = KediTemplatePromptBuilder(
                template=template,
                output_fields=tuple(asked_fields),
                captures_section=_captures_section(capture_procedures, direct=direct),
                mode=(
                    adapter.template_prompt_mode(profile)
                    if isinstance(adapter, SupportsTemplatePromptMode)
                    else "completion"
                ),
                fields_section=None if submissions is None else submissions.prompt_section(),
            )
            attachments = _prepare_attachments(
                self, media, profile=profile, adapter=adapter, tools=call_tools
            )
            prompt = prompt_builder.build().with_media(attachments)
            instruction_parts = (
                *prompt_builder.instruction_parts(),
                *(
                    _direct_instruction_parts(profile)
                    if direct
                    else self._agent_instruction_parts(profile, adapter)
                ),
            )
            if _may_name_media(typed_fields.values(), attachments, call_tools, profile):
                instruction_parts = (*instruction_parts, _media_output_instruction())

            with (
                _trace_call(prompt) as call,
                override_ctx,
                nullcontext() if submitted is None else submitted.no_rerun_after_acceptance(),
                nullcontext()
                if early is None
                else publish_stream(
                    StreamBuffer(), "fields", fields=early.fields, on_settle=early.resolve
                ) as sink,
            ):
                early_sink = sink if isinstance(sink, FieldSink) else None
                result_map = self._run_conversation_call(
                    adapter,
                    prompt,
                    produce_and_validate,
                    instructions=instruction_parts,
                    direct=direct,
                    tools=call_tools,
                    profile=profile,
                    # An agent whose fields are all `@` captures answers in text.
                    call_kind="produce" if asked_fields else "invoke",
                    output=(
                        SubmittedOutput(fields=submissions)
                        if submissions is not None
                        else SchemaOutput(schema=asked_fields)
                        if asked_fields
                        else TextOutput()
                    ),
                    conversation_state=conversation_state,
                    conversation_ticket=conversation_ticket,
                    lane_identity=lane_identity,
                    retain_failed_turn=parallel,
                )
                if call is not None:
                    call.output = result_map
        if not captured_evidence:
            record_future.set_result(None)
            return result_map

        unique_inputs: dict[str, DecisionInput] = {}
        complete_input_set = inputs_complete
        for item in resolved_inputs:
            previous = unique_inputs.get(item.identity.name)
            if previous is not None and previous != item.identity:
                complete_input_set = False
            unique_inputs[item.identity.name] = item.identity
        output_identities: list[DecisionOutput] = []
        for key in required:
            output_fingerprint = fingerprint_value(result_map[key])
            output_identities.append(
                DecisionOutput(
                    field_path=(key,),
                    fingerprint=output_fingerprint,
                    supported=output_fingerprint is not None,
                )
            )
        record = DecisionRecord(
            call_id=call_id,
            source=decision_source,
            prompt_fingerprint=_prompt_fingerprint(prompt),
            inputs=tuple(unique_inputs.values()),
            inputs_complete=complete_input_set,
            outputs=tuple(output_identities),
            evidence=captured_evidence[-1],
        )
        publish_decision_record(record)
        record_future.set_result(record)
        return result_map

    def finish_without_evidence() -> None:
        if not record_future.done():
            record_future.set_result(None)

    # Explicit sequential execution avoids a worker and returns concrete values.
    if not parallel:
        try:
            result_map = _produce()  # raises on the main thread, wrapped by the trace frame
        except BaseException:
            finish_without_evidence()
            self._cancel_conversation_turn(conversation_state, conversation_ticket)
            raise
        for key in required:
            declare_output(key, result_map[key])
        return {k: env[k] for k in required}

    # Parallel path. Snapshot the value-env by VALUE so the deferred worker sees the env as of
    # schedule time; copy_context() snapshots only the contextvar binding, leaving the dict
    # shared by reference, which would let later main-thread writes leak into a scheduled job.
    # Every per-call adapter scope (tool/profile ContextVars) is isolated per worker by the
    # copy_context() snapshot, so even tool-using templates pipeline safely.
    from kedi.lang.compiler.environment import snapshot_visible_values

    env_snapshot = snapshot_visible_values(env)

    def _job() -> Dict[str, Any]:
        # The job runs on a worker AFTER the originating template's trace frame has exited on the
        # main thread; attribute failures to the captured frames (carried via copy_context) so
        # errors still point at the template line.
        token = self._current_env.set(env_snapshot)
        try:
            return _produce()
        except KediExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001
            # build_execution_error keeps the provider error on `.original`, so the job-manager
            # retry policy can still classify it (a 429/timeout stays retryable) even though the
            # job surfaces the wrapped KediExecutionError. `from None` avoids re-chaining it.
            raise self.build_execution_error(exc) from None
        finally:
            self._current_env.reset(token)

    try:
        future = self._engine.schedule(deps, _job)
    except BaseException:
        finish_without_evidence()
        self._cancel_conversation_turn(conversation_state, conversation_ticket)
        raise

    def _finish_parallel_produce(completed: Future[Any]) -> None:
        # The engine can cancel or fail the Future before `_job` starts. In that case none of
        # `_job`'s exception handlers run, so settle the evidence reference here as well.
        finish_without_evidence()
        self._retire_conversation_turn_after_failed_future(
            conversation_state,
            conversation_ticket,
            completed,
        )

    future.add_done_callback(_finish_parallel_produce)
    self._register_outstanding(future)
    # With submit_outputs, each submitted field resolves when code submits it, so its
    # dependents start before the call ends; an `@` capture resolves with the call.
    views: Dict[str, Any] = {key: KediPromise(future, key) for key in required}
    if submitted is not None:
        views.update(submitted.views(future))
    if early is not None:
        views.update(early.views(future))
    for key in required:
        declare_output(key, views[key])
    return dict(views)
