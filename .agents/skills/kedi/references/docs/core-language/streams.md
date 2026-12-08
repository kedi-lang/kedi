# Streams

A `Stream[Commentary]` capture streams what an agent says while it works,
before its final answer:

```kedi
[answer: Stream[Commentary]] << Inspect the parser and report what breaks.
> show: `answer`
= <answer>
```

While the agent reads files and runs tools, `> show:` prints each message it
says before a tool call. The program then returns the final answer.

## A Stream Is a Capture

A stream is a capture like any other: a promise of the call's value. Its value
is the final answer, a `str`, exactly what `[answer] << ...` returns.
`<answer>`, Python (`` `answer` `` in an expression) and every other ordinary
read wait for that value:

```kedi
[answer: Stream[Commentary]] << Inspect the parser and report what breaks.
[summary] << Summarize <answer> in one sentence.
= <summary>
```

## Reading the Chunks

Two readers take the chunks instead, as they arrive:

- ``> show: `answer` `` prints each chunk and continues when the call ends. It
  shows the commentary only; read the value with `<answer>`.
- ``> loop [piece]: `answer`: `` runs once per chunk, in arrival order.

```kedi
[answer: Stream[Commentary]] << Inspect the parser and report what breaks.
[notes: list[str]] = `[]`
> loop [piece]: `answer`:
  `notes.append(piece.text)`
= <answer> (after <`len(notes)`> notes)
```

`piece` is a `Commentary`. `<piece>`, `str(piece)` and `piece.text` give its
text.

Each chunk is a completed message the agent said before a tool call: the same
commentary that [Stream Events](../agentic-engineering/stream-events.md)
publish. Provider deltas and hidden reasoning never stream, a subagent's
commentary is its own, and the final answer comes only as the value.

Every reader sees every chunk from the first. A stream can be shown and looped
over any number of times, also after its call has ended.

## Raw Text: `Stream[str]`

A `Stream[str]` capture streams the raw text instead: the visible text the
provider sends, as it sends it.

```kedi
[story: Stream[str]] << Write a short story about <topic>.
> loop [piece]: `story`:
  `typewriter(piece)`
[summary] << Summarize <story>.
```

- **Chunks are strings of any size.** A chunk may be a token, a word or a batch,
  depending on the provider; do not rely on its size.
- **`> show:` prints one line.** ``> show: `story` `` prints the chunks on one
  line as they arrive and ends the line when the stream ends, also when it fails.
- **Only visible text streams.** Thinking, tool-call arguments and hidden
  reasoning never do, and a subagent's text is its own.
- **The value is the final answer.** In a call without tools, the chunks join
  into the value. With tools, the chunks also carry the text the model says
  before each tool call, so they need not.
- **Only this call streams.** Its own model requests stream; every other call
  keeps its ordinary requests.
- **No retry after the first chunk.** Once a chunk has arrived, no model request
  is retried or sent to a fallback model, since readers have already seen its
  text.

## Speech: `Stream[Audio]`

A `Stream[Audio]` capture streams speech while the model speaks. `Audio` comes
from `> import: media`.

```kedi
> import: media
[speech: Stream[Audio]] << Read the release notes aloud.
> loop [chunk]: `speech`:
  `player.write(chunk.data)`
```

- **Chunks are `AudioChunk` values,** with `data` (bytes), `sample_rate` (an
  int) and `format`, `"pcm16"` or `"mp3"`.
- **`pcm16` plays as it arrives.** It is signed 16-bit little-endian mono PCM
  with no header. Each chunk holds whole samples, so chunks join by
  concatenation; Kedi re-frames what the provider sends at sample boundaries.
- **`mp3` chunks are opaque slices** of an MP3 stream.
- **The value is the speech,** exactly what `[speech: Audio] <<` gives: WAV for
  `pcm16`, MP3 for `mp3`. `> show:` shows that value once the stream ends, not
  each chunk.
- **Only models that stream speech can run it.** Such a model has a
  `kedi_speech_stream` method, as a package's text-to-speech model can (see
  [Publishing Models](../adapter-development/publishing-models.md)). Realtime
  models, and LangChain's Gemini and OpenAI audio models, are refused before
  any request; capture their speech as `[x: Audio]`.
- **A call that names an audio does not stream.** With attachments, or a tool
  that returns audio, the model names an audio instead of speaking, so Kedi
  refuses the stream.

## Typed Output: `Stream[Report]`

A `Stream[Report]` capture, for a type with fields, streams its output's fields
as the model writes them.

```kedi
~Report(title, risks: list[str], score: int)
[report: Stream[Report]] << Review <<diff>>.
> loop [snap]: `report`:
  `print(snap.ready_fields())`
= `report.score`
```

- **Chunks are `StreamSnapshot` values,** one each time fields finish. A field
  finishes when its value has closed in the model's output (the next field or
  the end of the object follows it) and validates against the field's type. Only
  top-level fields stream: a list or a nested object finishes when it closes.
- **A snapshot reads finished fields.** `snap.title` gives the value the field
  has in the `Report`. A field still streaming raises `FieldNotStreamed`, a
  `LookupError`; a name the type does not have raises `AttributeError`.
  `snap.is_ready("title")` and `snap.ready_fields()` tell which have finished.
- **`> show:` prints each field once,** as it finishes: `str(snap)` gives the
  fields that snapshot added, one `name: value` line each.
- **The value is the `Report`,** exactly what `[report: Report] <<` gives. The
  last snapshot holds every field, also one the model left to its default.
- **A field that streamed stays.** When the output fails validation and the
  model corrects it, the correction fills the fields that had not streamed; a
  field that had streamed keeps the value readers saw, and the `Report` is
  validated again with it.
- **Fields stream from the output call.** A model that writes its output as
  text (native or prompted output) streams it the same way in direct mode; in
  agent mode, its fields arrive with the last snapshot.

## Early Template Fields: `early_fields`

A template's fields can resolve the same way, each as soon as its value
closes, with `early_fields: enabled` in `> settings:` (default disabled).

```kedi
> settings:
  early_fields: enabled
>> The topic of <<ticket>> is [topic] and its priority is [priority: int].
>> Draft a reply about <topic>.
```

The second template needs only `topic`, so it starts as soon as `topic` has
closed in the first answer, before `priority` is written.

- **Disabled changes nothing.** Without the setting no request streams, and each
  template resolves its fields when its call ends.
- **Only where it can help:** in the parallel engine, outside a conversation, on
  an adapter with `partial_outputs`, and for fields the model writes (not an `@`
  capture, a media field or a field CodeMode code submits). Elsewhere the setting
  is ignored.
- **A field that resolved stays.** An output correction cannot change it.
- **No retry after the first early field.** The call's other fields fail with
  its error instead.


The call is an ordinary text call, or a typed one for `Stream[Report]`:

- history records its value;
- `> budget:` counts its model requests as for any call, and its usage is reported
  when it ends;
- hooks see the value.

Once the first chunk has arrived, Kedi never restarts the call, since readers
have already seen that chunk. Recovery inside the agent's run still applies: an
adapter's request retries and fallback models retry only the failing model
request, so no chunk repeats. A failure the run does not recover from ends the
stream. Its error is raised when a `> loop` over the stream has read the chunks
before it, and when the value is read.

## Adapters

A `Stream[Commentary]` capture needs an adapter that publishes its commentary,
the `stream_events` capability:

- Pydantic AI, LangChain, the Claude Agent SDK, Codex, ACP and A2A;
- JSON-RPC bridges that negotiate `events`.

Any other adapter fails before the call, and the editor reports it.

A `Stream[str]` capture needs the `text_deltas` capability instead: Pydantic AI,
LangChain, Claude Agent SDK and Codex. Claude Agent SDK asks for partial messages
only for such a call. Other adapters fail before the call, and the editor reports
them.

A `Stream[Audio]` capture needs the `audio_deltas` capability: Pydantic AI,
LangChain, and JSON-RPC bridges that negotiate `audioDeltas`. Its speech request counts once, whether it ends, fails or is
cancelled, and ending early closes the model's stream.

A `Stream[Report]` capture needs the `partial_outputs` capability: Pydantic AI,
in direct and agent mode. No request is retried after the first snapshot.

Kedi runs independent calls concurrently, so `> show:` prints the chunks while
the call runs. With `KEDI_PARALLEL=0`, calls run one at a time, and a stream's
chunks are read after its call has ended.

An input in the Kedi REPL waits for its calls before it ends, so a stream shown
in a later input replays its chunks. The REPL shows every call's commentary
while it runs anyway: see [Progress](../tooling/repl.md#progress). A Kedi
Notebook cell works the same way and shows its output as it prints it, so a
stream shown in the cell that makes its call appears as it arrives.

## Limits

`Stream[Commentary]`, `Stream[str]`, `Stream[Audio]` and `Stream[Report]` are,
for now, the only streams, and only a raw capture streams. A type without fields
(`Stream[int]`), a template field, a procedure return or a nested type
(`list[Stream[Commentary]]`) cannot stream, and Kedi and the editor refuse
them.
