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

Session input is text, like `> send` input: no output captures and no
references (`<<x>>`). With `KEDI_PARALLEL=0`, each turn runs where its input is
given, and its events wait for the loop.

Realtime speech sessions, with audio input, barge-in and tools during the
exchange, are coming next (kedi-lang/kedi#248).
