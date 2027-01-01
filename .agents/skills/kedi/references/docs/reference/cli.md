# CLI Reference

## Invocation

```text
kedi SOURCE [OPTIONS] [PROGRAM_OPTIONS]
kedi -c SOURCE_TEXT [OPTIONS] [PROGRAM_OPTIONS]
kedi --version
kedi --idle [RUNTIME_BACKEND_OPTIONS] [--record] [--load SESSION_PATH] [--no-color]
kedi SOURCE --durable [DURABLE_RUN_OPTIONS] [PROGRAM_OPTIONS]
kedi durable --list [--journal PATH]
kedi durable --show RUN_ID [--journal PATH]
kedi durable --forget RUN_ID [--journal PATH]
kedi parse SOURCE
kedi SOURCE --parse
kedi install [PACKAGE.KEDI]
kedi add PACKAGE_NAME
kedi add git+https://github.com/OWNER/REPOSITORY.git
kedi skills add --path SKILL_DIRECTORY
kedi skills add --repo OWNER/REPOSITORY
kedi a2a serve SOURCE --entry PROFILE [OPTIONS]
kedi notebook [--host HOST] [--port PORT] [--python PATH] [--cwd PATH] [--token TOKEN] [--no-open]
```

Use `kedi --help`, `kedi install --help`, or `kedi add --help` for the relevant
usage surface. `kedi --version` prints the installed Kedi version.

`-c/--command` supports direct execution and `--parse` only. It cannot be
combined with tests, evals, or optimization because those modes require a
source-file identity and adjacent artifacts.

## Runtime Backend Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--adapter NAME` | `pydantic` | Direct mode, one request per model call: `pydantic` or `langchain` (env `KEDI_ADAPTER`) |
| `--agent NAME` | none | Agent mode, an agent run per model call: `pydantic`, `langchain`, `claude`, `codex`, or `acp` (env `KEDI_AGENT`) |
| `--adapter-model MODEL` | `openai/gpt-6-luna` | Default model identifier |

`--adapter` and `--agent` are mutually exclusive, and `--adapter` refuses a
harness: a harness only runs agents. They match `> adapter:` and `> agent:` in
source, which override them in their scope (see
[Direct and Agent Mode](../agentic-engineering/backend-selection.md)). A2A is
not an `--agent` value: remote A2A agents are served with `kedi a2a serve` (see
[A2A Server](#a2a-server)).

## Interactive Mode

`kedi --idle` starts a process-local incremental session. It uses `+++` for a
new fragment and `...` for continuation input. Enter an empty continuation line
to execute a buffered multiline fragment. `:multiline` opens a one-shot editor
that submits on a complete double Enter; `Alt+Enter` forces submission.
`:show <expression>` inspects a value, `help` displays command help, and
`:exit`, `Ctrl+C`, or `Ctrl+D` closes the session.

`:dump` writes a strict snapshot and prints
`kedi --idle --load <session_path>`. `--record` performs that dump automatically
before the REPL exits. `--load` restores the supplied snapshot and keeps
recording subsequent changes to the same file.

`--snapshot-format portable|python` selects the format for `:dump`/recording.
New sessions default to the existing pickle-free `portable` format. Python mode
requires `kedi[snapshots]`; resuming it requires `--trust-snapshot`, acknowledging
arbitrary Python code execution and possible saved credentials. A loaded Python
session retains its format unless explicitly overridden. Format selection requires
`--idle`; trust acknowledgement requires `--idle --load`.

Live Kedi and embedded-Python syntax highlighting is enabled by default while
preserving the shared REPL history. `--no-color` disables input highlighting and
REPL error colors; a nonempty `NO_COLOR` environment variable does the same.
Redirected input or output uses plain line input. The existing `--highlight`
flag remains supported. Interactive mode accepts `--adapter`, `--agent` and
`--adapter-model`. It rejects a source
file, `-c/--command`, program arguments, `--parse`, `--test`, `--eval`, and
`--optimize`. `--record`, `--load`, `--highlight`, and `--no-color` require `--idle`. See
[Interactive Execution](../runtime/interactive-execution.md)
for state persistence, native results, imports, history, and complete terminal
behavior.

## Durable Run Options

`kedi SOURCE --durable` records the run's steps in a journal, so the same run can
continue after it stops. It needs `kedi[durable]`. See
[Durable Runs](../runtime/durable-runs.md).

| Option | Default | Meaning |
| --- | --- | --- |
| `--durable` | off | Record the run, and continue it when the journal has it |
| `--run-id ID` | a new name | Name of the run; the name of a recorded run continues it |
| `--journal PATH` | `.kedi/durable.sqlite` | Journal file |
| `--interrupted-tools MODE` | `rerun` | A tool or Python the last attempt was cut in: `rerun` it with a warning, or `ask` first |
| `--lenient` | off | Go on with a program that was edited, or other package versions, and ask on the terminal before a finished step runs again |
| `--go-back` | off | For this start: finished steps may run again where the run needs that to go on |
| `--keep-artifacts` | off | Keep every artifact for the whole run, whatever `ttl` the program sets |
| `--artifact-expiry DURATION` | none | End each artifact this long after it was made (`24h`, `90m`, `2d`) |

The other options are usage errors without `--durable`. `--durable` runs a program
file: it cannot be combined with `-c`, `--idle`, `--parse`, `--test`, `--eval`,
`--optimize`, or `--no-cache`.

## Validation and Generation Options

| Option | Meaning |
| --- | --- |
| `--test` | Run all `@test:` cases and stop |
| `--eval` | Run all `@eval:` suites and stop |
| `--optimize` | Optimize every eligible `> optimize:` span before continuing |
| `--forms PATH` | Run validated forms in place of group bodies; works with runs, `--test`, `--eval`, and `-c` |
| `--no-cache` | Disable/remove `> auto:` codegen cache for this command |
| `--quiet` | Suppress codegen and GEPA progress |
| `-p`, `--parse` | Parse source without compiling or executing |

Combining `--test` and `--eval` is a usage error
(`--test and --eval cannot be combined.`). Run each validation mode separately.

## Code Generation Options

| Option | Default |
| --- | --- |
| `--codegen-agent` | `pydantic_ai` |
| `--codegen-model` | `openai/gpt-6-luna` |
| `--codegen-retries` | `5` |

The alternate codegen agent is `mock`, intended for deterministic tests.
Retries count generation stages. `--codegen-retries 0` means no retries (the
default is 5). `--test` forwards the codegen options (`--codegen-agent`,
`--codegen-model`, `--codegen-retries`) and `--quiet` to the codegen step, so
test runs use the same generation settings as a normal run. Generated
implementations are cached beside the source as `SOURCE.cache.kedi`.

## Optimizer Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--optimizer` | `mock` | `mock` or `gepa` |
| `--optimizer-model` | `openai/gpt-6-luna` | GEPA main model |
| `--optimizer-reflection-model` | `openai/gpt-6.1-sol` | GEPA reflection model |
| `--optimizer-max-metric-calls` | `100` | Optimization evaluation budget |
| `--optimizer-model-max-tokens` | `8000` | Main-model output limit |
| `--optimizer-reflection-model-max-tokens` | `32000` | Reflection output limit |
| `--optimizer-reflection-minibatch-size` | `3` | Examples before reflection |
| `--optimizer-max-validation-examples` | all | Explicit validation-set cap |
| `--optimizer-fresh` | false | Delete prior optimized state/checkpoints |

`--optimize` does not imply GEPA; the CLI default optimizer is `mock`.
`--optimizer-fresh` removes `.optimized.json`, `.optimized_scores.json`, and
`.gepa/` artifacts. It does not control codegen cache.

## Program Arguments

Unrecognized options after the source are parsed into the reserved `args`
binding:

```bash
kedi report.kedi --incident-id 42 --dry-run
```

```kedi
[incident_id: int] = `int(args.incident_id)`
[dry_run: bool] = `args.dry_run is True`
```

Hyphens normalize to underscores. `--key value` stores a string; a flag without
a value stores `True`. The first duplicate option wins. Non-option extra tokens
are ignored. An explicit empty value such as `--name ""` stays an empty string.
Missing attributes read as `None`. A name that matches a dictionary method, such
as `--items` or `--keys`, reads by key: `args["items"]`.

## Package Commands

`kedi install` accepts zero or one manifest path and defaults to
`./package.kedi`. `kedi add` accepts exactly one registry name or credential-free
GitHub `git+https` URL. Package subcommands reject ordinary runtime options.

## Inspection Commands

`kedi explain SOURCE` inspects the model calls a program would make without
running it. It accepts the same `--adapter`, `--agent` and `--adapter-model`
selection as an ordinary run.

`kedi durable --list` lists the durable runs in the journal, and
`kedi durable --show RUN_ID` shows one run and its steps. `kedi durable --forget
RUN_ID` deletes a run with its steps and artifacts. All read
`.kedi/durable.sqlite` unless `--journal PATH` names another file.

`kedi adapter check MODULE:CLASS [--json]` runs the adapter conformance kit
against `CLASS.for_conformance(base_url)` and exits 1 when a check fails. The
report also counts skipped scenarios and lists `AgentAdapter` methods the
adapter does not implement. See
[Testing an Adapter](../adapter-development/testing.md#conformance-check).
`kedi adapter check --bridge COMMAND [--json]` runs the JSON-RPC conformance
fixtures against the bridge `COMMAND` starts, in test mode. See
[JSON-RPC Bridges](../adapter-development/json-rpc-bridges.md#conformance).

`kedi audit` checks installed package receipts for yanked or revoked registry
commits, and installed packages for missing or unsatisfied Kedi dependencies. It
accepts no arguments.

`kedi remove PACKAGE-NAME [--dry-run] [--with-python-dependencies]` removes an
installed package, everything its install record lists, and the dependencies
it leaves orphaned. It refuses a package another installed package needs.
`kedi python install REQUIREMENT...` installs Python packages into the
interpreter running Kedi. See [Package Commands](../tooling/package-commands.md).

`kedi debug --stdio` starts the optional Kedi Debug Adapter Protocol backend
for an editor. It accepts only `--stdio`; the selected Python needs
`kedi-debugger` installed (for a source checkout, install the `debugger/`
package in that environment). See [Debugger and Inspector](../tooling/debugger.md).

## A2A Server

`kedi a2a serve SOURCE --entry PROFILE` exposes one exported profile through
the official A2A protocol server. Install `kedi[a2a]` first.

| Option | Default / meaning |
| --- | --- |
| `--entry NAME` | Required exported profile |
| `--host`, `--port` | `127.0.0.1`, `8000` |
| `--public-url URL` | Required for a non-loopback bind |
| `--rpc-path PATH` | `/a2a` |
| `--auth` | `basic`, `bearer`, or `api-key`; default `basic` |
| `--username` | Basic username; default `kedi` |
| `--secret-env`, `--secret-file` | Secret reference; mutually exclusive |
| `--api-key-header` | API-key header; default `X-API-Key` |
| `--allow-unauthenticated` | Explicit loopback-only development mode |
| `--model` | Server entry model override |
| `--state-dir PATH` | Persist A2A tasks and sessions across restarts; also `KEDI_A2A_STATE_DIR` |
| `--max-concurrency` | Concurrent profile executions; default `4` |
| `--max-pending-tasks` | Global and per-principal pending bound |
| `--max-sessions` | In-memory principal/context session bound |
| `--max-request-bytes` | HTTP request body bound |
| `--max-input-chars` | Task text bound |
| `--max-response-bytes` | Result bound |
| `--max-tasks-per-principal` | Retained task bound |

See [A2A Cloud Agents](../agent-adapters/a2a.md) for authentication, structured
results, lifecycle recovery, and deployment limits.

## Notebook Command { #notebook-command }

`kedi notebook` dispatches to the separately installed `kedi-notebook` package.
The source checkout supports `uv run --extra notebook kedi notebook` once its
notebook submodule is initialized. See [Local Notebook](../tooling/notebook.md).

| Option | Default / meaning |
| --- | --- |
| `--host` | `HOST` or `127.0.0.1` |
| `--port` | `PORT` or `8788` |
| `--python PATH` | Additional base interpreter; repeatable |
| `--cwd PATH` | Current directory; import and host command base |
| `--token TOKEN` | `KEDI_NOTEBOOK_TOKEN`; required for non-loopback serving |
| `--no-open` | Do not open the browser automatically |

Use `kedi-notebook --help` for the notebook server's full option list. These
are notebook options, not flags for ordinary `kedi program.kedi` execution.

## Skill Installation

`kedi skills add` requires exactly one of `--path` or `--repo`. The source must
provide a root `SKILL.md`. Installation copies that skill into
`$KEDI_HOME/registry/skills`; it does not activate it in a program. See
[Skills](../agentic-engineering/skills.md) for loading and trust boundaries.

## Exit and Output

Success exits `0`. Parse, compile, execution, validation, codegen, optimization,
package, and usage failures exit nonzero and render source-aware diagnostics
when available. Test mode exits `1` when any case fails; eval mode exits nonzero
for suite/configuration failures.

Ordinary top-level return values are written to stdout. Diagnostics and failed
operation details use stderr. `--quiet` does not hide final results or errors.
