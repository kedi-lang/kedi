# Durable Runs

A durable run writes each finished step of a program to a journal on disk: model
requests, tool calls, and the program's Python. If the run stops (the process is
killed, the machine restarts, an error ends it), start it again under the same
name. Finished steps are read back and not done again, and the program goes on
from where it stopped.

Use it for a program that runs long, costs money, or changes something outside
itself: a report built from forty requests, a batch that sends mail, an agent
that works through a queue.

Durable runs are a beta. They need Linux or macOS. What they do not cover yet
stops the run with an error that names it, see [Not Durable Yet](#not-durable-yet).

## Start and Continue

```bash
pip install "kedi[durable]"
kedi report.kedi --durable --city Ankara
```

Kedi names the run, and says on standard error how to go on with it:

```text
Durable run report-20261223-091502-3fa2 is new. Journal: /home/ada/reports/.kedi/durable.sqlite
If it stops, continue it with:
  kedi report.kedi --durable --run-id report-20261223-091502-3fa2 --city Ankara
```

The result goes to standard output, as in any run. `--run-id report-monday` gives
the run a name of your own: the first command with that name starts the run, and
the next ones continue it. A run that has finished prints its result again and
does nothing else. So a job that runs every night needs a new name each night.

Continue a run from the folder it was started in: its journal is there, and so
are the files and the agent sessions it works with.

`--adapter` and `--agent` choose the backend as in any run, Codex and Claude
included.

## What a Continued Run Does

| Step | It had finished | The stop cut it |
| --- | --- | --- |
| A model request | Its answer is read back; no request is sent | It is sent again |
| A tool call | Its result is read back; the tool does not run | It runs again, or Kedi asks first |
| Python in the program | Its value is read back, and what it changed in the program's values; it does not run | It runs again, or Kedi asks first |
| A hook, a guard or an approval | What it decided is read back | It decides again |
| A turn of Codex, Claude or another agent | Its answer is read back; the agent is not asked | See [Agents That Run Their Own Loop](#agents-that-run-their-own-loop) |

Requests and tool calls that are read back count against `> budget:`, as they
did the first time. What failed with an error that ended the run is done again,
without asking.

The prelude runs on every start, and so do type expressions and the defaults of
parameters. Its data stays what it was at the first start, though: if it read a
file, the clock or a random number, a continued run gets what the first one got.
Values from the environment (`os.environ["CITY"]`) are read anew, and secrets among
them are not written down. A connection or a client is each start's own.

What the program's steps did to a value of the prelude, or of a Python file of
yours that it imports (a log, a cache, a counter), is put back as the run comes to
those steps. An object that several names or lists hold is still one object. A
request that finished showed the model a list or a table as it was at that moment;
the text is in the journal, and it is not made again.

A step ends after the requests made in it. A tool that asks something and does
not read the answer gives its own result only once that request is over, so that
a stop in between cannot lose it. If the request fails, the run ends with its
error, and the next start sends it again.

## Steps That Were Cut

A tool that started and has no end in the journal may have done its work: the
mail may be out. Kedi cannot tell. `--interrupted-tools` says what happens then:

- `rerun`, the default, runs it again and prints a warning.
- `ask` asks on the terminal first. Without a terminal the run stops with
  `UnknownOutcome` at that step, before it runs.

Python that was cut follows the same setting. The journal has each step before the
next one starts, so a step that ended is not done again when the process dies.
Only a power cut can take the last few lines of Python with it; what a tool or a
request did is on the disk by then.

A tool that only reads can say so, and then runs again under either. A procedure
says it in its `> tool:` block, a Python function with
`@kedi.tool(risk="read_only")`:

```kedi
@lookup(city: str) -> str:
  > tool:
      risk: read_only
  = `{"Ankara": "sunny"}.get(city, "unknown")`
```

A call that was cut and needs an approval is asked about again before it runs
again. The approval of a call that finished stands.

A `pre_tool_use` hook counts as part of its tool on Pydantic AI and in a turn of
Codex or a bridge: a run cut inside that hook asks too, though the tool had not
started.

## Agents That Run Their Own Loop

A request to Codex, Claude, an ACP or A2A agent, or a JSON-RPC bridge is one
turn of that agent. The Kedi tools it called are steps of their own: what they
finished is read back even when the turn was cut.

| Agent | A turn the stop cut |
| --- | --- |
| Codex | Goes on in its thread: Codex is asked to continue without repeating finished steps |
| Claude | Goes on from its last finished tool result, in a copy of its session |
| A2A | The agent's task is followed to its answer; the message is not sent again |
| ACP, JSON-RPC bridge | The turn is sent again |

Codex goes on in a thread the run knows: that of an earlier turn of the same
conversation (`> history: enabled`). A first turn is sent again, on a new thread.

If Codex or Claude calls a Kedi tool again that had finished, the run cannot tell
whether that is the same call or a new one, and stops. A tool declared
`risk: read_only` simply runs again.

What an agent did with its own tools (a shell command, a file it wrote) is not in
the journal, so a cut turn follows `--interrupted-tools` too. An A2A task that is
followed does not: nothing is sent twice. A message to an A2A agent that failed
before the agent named a task counts as cut, since the agent may have it.

These rules are tested with scripted agents. A cut turn of Codex, an ACP agent,
an A2A agent and a JSON-RPC bridge was also continued with a local endpoint in the
model's place. Real models, and Claude Code itself, were last tried on an earlier
state of this code.

## When Something Changed

A run continues as it was started. If something is different, it stops with an
error that says what. Changes to the program, the versions and the settings are
found before anything runs; a step that is not the recorded one, when the run
comes to it.

| Changed | Error | With `--lenient` |
| --- | --- | --- |
| The program: its file, a module it imports, a Python file of yours it uses, its generated procedures | `ProgramChanged`, with the files | What was changed or added runs, and so does what had finished after it |
| A step that is not the one recorded in its place | `Divergence` | That step runs, and so does what had finished after it |
| What a finished step read: a value of the prelude, or a variable of the environment in it | `Divergence`, with the name | The same |
| The version of Kedi, Pydantic, Pydantic AI or LangChain | `RunChanged` | A warning; the records are read |
| The arguments, the adapter or the model | `RunChanged` | The same error: start a new run |

Before finished steps with effects run again, `--lenient` names them and asks on the
terminal. `--go-back` says yes to that in advance, for this start. Model requests
and tools that only read run again without a question.

A file, a database or a service that a *step* reads can say something else after a
stop too. The run does not see that: what had finished keeps what it got.

## Write a Program That Continues Well

- **Keep effects out of the prelude.** It runs on every start. Send, write and
  delete in a tool or a Python line. A line of the prelude that opens a file for
  writing stops the run before it does.
- **Keep data in the prelude, not something that is used up.** A generator, a
  queue or a file that is read bit by bit would begin again after a stop, so the
  run does not start with one: write `list(...)`, or make it in the line that uses it.
- **Let tools and handlers keep state in the prelude,** not in a value the
  program binds. A tool, a hook or an approval handler that changes a binding
  stops the run with an error, since the journal does not hold that change. A
  Python line and a tool that is a Kedi procedure can change both.
- **Make a tool safe to run twice where you can:** give it an id the other side
  checks before it acts again.
- **Keep connections in the prelude.** Values of the program are written to the
  journal, and an open file or a client cannot be. Kedi names the statement that
  tried.

Some limits to know:

- **Tools that run at the same time and change the same value.** What they did is
  put back in the order they did it. But if the stop cut one of them after another
  had finished, the run stops with `Divergence`: the finished one's record holds
  the value as it was then, and the journal cannot tell whether the cut one had
  changed it already. With `--go-back` the run goes back to before the finished
  one, so both run again, and so does everything that came after them. The error
  names the steps that would. A turn of a coding agent cannot be taken back: the
  run stops there all the same. Give each call a value of its own, and put them
  together afterwards.
- **The items of a `> map:` run one after another,** so that what they change is
  put back in one order. Requests in the loop itself still run at the same time.
- **A hook or an approval handler inside a turn of Claude, or about a tool of
  Codex's own,** cannot change a value of the prelude: the run stops with an
  error. No handler can put an object that the program binds into one.
- **What an [MCP](../agentic-engineering/mcp.md) server keeps for its session** (an
  open page, a transaction) is not in the journal. A continued run starts the
  server anew and reads the finished calls back without asking it, so the next call
  meets a fresh session.
- **Large values take time.** Kedi compares the values of the prelude a step can
  change, before and after it: about 30 ms for a list of 200,000 numbers, and
  nothing you would notice for small ones.

## Artifacts

A durable run keeps its [artifacts](tool-artifacts.md) on disk beside the
journal. They last for the whole run, unless the program sets a `ttl`.
`--keep-artifacts` keeps them whatever the program sets, and
`--artifact-expiry 24h` ends each that long after it was made. The time the run
was down counts.

## The Journal

The journal is `.kedi/durable.sqlite` in the working directory, or the file
`--journal` names. One journal holds many runs:

```bash
kedi durable --list
kedi durable --show report-20261223-091502-3fa2
kedi durable --forget report-20261223-091502-3fa2
```

`--forget` deletes a run, its steps and its artifacts.

A run is `running`, `finished`, `failed`, `interrupted` (Ctrl-C) or `stopped`
(its process died). Only one process can go on with a run at a time: it holds a
lock file beside the journal, and the system releases it when the process ends.
A run that died can therefore go on in a new container or on another machine, as
long as the journal is the same file.

The journal holds what the steps returned as it was, secrets included, so only
your user can open it and the folder of artifacts beside it, and Kedi keeps it out
of Git. It also holds Python pickles, which can run code when they are read:
continue only runs from a journal you wrote.

Finish your runs before you upgrade Kedi. A new version may not read the journal
of an older one, and says so.

## From Python

```python
import kedi_durable

outcome = kedi_durable.run("report.kedi", run_id="report-monday", args={"city": "Ankara"})
print(outcome.result)
```

`run()` takes the settings above by the same names (`interrupted_tools="ask"`,
`divergence="lenient"`, `go_back=True`, `journal=...`), and `adapter=` with `mode="direct"` or
`mode="agent"`.

## Not Durable Yet

A program that uses one of these stops with an error that names it:

- before its first request: `> session`, a `Stream[...]` or `Audio` output,
  `early_fields:`, `realtime:`, `> subagent:`, `> task`, a tool capture
  (`[x @tool]`), `> codemode:`, native compaction (`compaction_mode:`), and an
  `> auto:` procedure that is not generated yet (run the program once without
  `--durable`);
- when it comes to it: a decision model, a package adapter written as a Python
  class, code mode or a subagent a Python capability brings, and one statement
  that two threads run at the same time (loop iterations are told apart).

`--durable` runs a program file. It does not go with `-c`, `--idle`, `--parse`,
`--test`, `--eval`, `--optimize` or `--no-cache`.
