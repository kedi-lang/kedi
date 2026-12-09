# Sessions

A session is an open-ended exchange with a model. It takes input as it goes and
says things back, until the program closes it.

```kedi
> profile: helper:
  > instructions: Be brief.
> session [chat]: helper:
  >> Greet the user.
> loop [event]: `chat`:
  > if: `event.kind == "turn_complete" and done()`:
    > close: chat
  > if: `event.kind == "turn_complete" and not done()`:
    > send: chat:
      >> <next_line()>
> close [result]: chat
= `result.text`
```

- `> session [call]: profile:` opens a session with its first input, one `>>`
  template.
- `> send: call:` gives it more input; `> interrupt: call:` cuts the running
  turn short and gives new input instead.
- A `> loop` over the handle reads its events.
- `> close [result]: call` ends it and binds its result.

## Turns

Each input is one turn. A text session runs a turn as an ordinary call with
the profile: its model, tools, budget, usage and hooks apply. The turns form a
conversation of the session's own, so the model sees the session's earlier
turns whatever `> history:` says, and the program's other calls never see them.
The profile's adapter must keep a conversation (stateful history, as
`> history: enabled` needs); on one that does not, `> session` fails.

## Events

A loop reads one `SessionEvent` at a time:

| `event.kind` | Meaning |
| --- | --- |
| `text` | the model's text for a turn, in `event.text` |
| `turn_complete` | the turn ended |
| `interrupted` | a turn was cut short by `> interrupt` or `> close` |
| `error` | a turn failed, in `event.error`; the session stays open |

Each event is read once: a later `> loop` continues where the last one stopped.

## Ending a Session

- **The loop ends when the session ends.** Close it from the loop, typically on a
  `turn_complete`, or the loop waits for more input.
- **A name bound in a loop body does not outlive the loop,** so close the
  session there with `> close: chat` and bind the result after the loop. Closing
  a closed session again only binds its result.
- **`> interrupt`** drops input waiting behind the running turn. A turn cut short
  or failed stays in the result's transcript but not in the session's
  conversation.
- **The result.** `result.transcript` lists each turn (`speaker`, `user` or
  `model`, and `text`); `result.text` is the model's last text.
- **A session belongs to its invocation,** as a task does. One the program never
  closed is closed when the invocation ends, and the invocation fails.
  Interrupting the program, as Kedi Notebook's interrupt does, ends its sessions.

Session input takes no output captures. A reference (`<<photo>>`, `<<clip>>`)
attaches a value to the turn, as in a model prompt: a text session's model gets
it as an attachment. `> send` to a subagent task takes text only. With
`KEDI_PARALLEL=0`, each turn runs where its input is given, and its events wait
for the loop.

## Realtime Sessions

When the profile's `> model:` is a realtime model Pydantic AI knows
(`openai/gpt-realtime`, `google/gemini-3.1-flash-live-preview`,
`xai/grok-voice-latest`, …), the session holds one realtime connection from
`> session` to `> close`, and the model speaks. For a realtime model Kedi does
not know by name, `realtime: enabled` in `> settings:` makes the session
realtime; `realtime: disabled` makes it a text session whatever the model:

```kedi
> profile: voice:
  > model: openai/gpt-realtime
  > use: weather
  > settings:
      voice: marin
> session [call]: voice:
  >> What is the weather in Paris?
> loop [event]: `call`:
  > if: `event.audio is not None`:
    `speaker.play(event.audio)`
  > if: `event.kind == "turn_complete"`:
    > close: call
> close [result]: call
= `result.text`
```

| `event.kind` | Meaning |
| --- | --- |
| `speech` | the model's voice as it speaks: an `AudioChunk` in `event.audio` (PCM16, as `Stream[Audio]` chunks are), or its next words in `event.transcript` |
| `text` | what the model said in the reply, whole |
| `turn_complete` | the model has answered everything given so far; input sent while it answers is answered in the same turn |
| `transcript` | what the user said, heard from audio input, when the model transcribes it |
| `tool_call` | the model called the tool in `event.tool` |
| `interrupted`, `error` | as in a text session |

- **Tools and hooks.** The model calls the profile's tools during the exchange,
  with the approvals and hooks an agent run applies. Each turn's input goes
  through the adapter's `user_prompt_submit` hooks, as a call's prompt does.
- **Budget, usage and tracing.** Each model response is a request for
  `> budget:`. One the program's input asks for is admitted before the input
  goes out; the others (after a tool's result, to speech, or started by the
  model) are counted when the turn ends, and a refusal ends the session. Each
  reply's usage is reported and Kedi traces it as an agent call (`run_agent`);
  usage the provider reports as the session ends counts too.
- **Interrupting.** `> interrupt` cuts the reply the model is giving; what the
  model had said when it stopped stays in the transcript. While no reply is
  being given (a tool runs, or an earlier cut has not settled), it gives its
  input as `> send` does. Input given while spoken input (a clip or a live
  stream) is still going out waits for its end; a `> interrupt` that cuts a
  reply stops the spoken input and drops what waits, and where the model takes
  manual turn control (OpenAI) the audio the cut turn had sent is discarded. It
  needs a model that supports interruption; otherwise it fails, and `> send`
  queues the input instead. When the user speaks over the model, its reply is
  cut the same way.
- **Adapters.** Realtime sessions need an adapter with the `sessions` capability
  (Pydantic AI). Any other adapter fails at `> session`, and the editor reports
  it.
- **What a session leaves out.** A realtime model answers turns without Pydantic
  AI's agent graph, so a profile with `> output:`, `> codemode:` or
  `> fallback:` fails at `> session`, and no history processing runs.
- **Audio input.** A turn with a referenced `Audio` value (`>> <<clip>>`,
  16-bit PCM WAV of any rate and channel count) is a spoken turn: Kedi sends it
  at the model's rate, in 20 ms frames no faster than it plays (as a microphone
  would), and 1.5 s of silence after it lets the model's voice activity
  detection end the turn. A referenced `Stream[Audio]` is heard live, as its
  chunks arrive, at the same pace. The turn's text and images go first, as context, and a
  referenced text value goes as a note (`city: Paris`). An image needs words or
  audio beside it, and a value holding media is refused.
- **Transcript.** A realtime session's transcript comes from the session's
  history as it closed: what each side said, in order, cut replies included.
