from __future__ import annotations

import ast
import asyncio
import base64
import builtins
import hashlib
import hmac
import json
import keyword
import re
import secrets
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from pydantic_core import to_jsonable_python
from pydantic_monty import (
    AsyncMonty,
    AsyncMontySession,
    CollectString,
    MontyCrashedError,
    MontyError,
    MontyRuntimeError,
)

from kedi.agent_adapter.approvals.policy import ToolApprovalDenied
from kedi.agent_adapter.hooks.models import HookDeniedError
from kedi.agent_adapter.tools.media import sandbox_value
from kedi.errors import KediExecutionError
from kedi.run_budget import RunBudgetExceeded

from ..tools.dispatch import SequentialDispatchGate as _SequentialDispatchGate
from ..tools.records import ToolResultHandoff, defer_tool_handoff
from ..tools.specs import ToolResultAdmitter
from .errors import (
    CodeModeBoundaryError,
    CodeModeCatalogError,
    CodeModeCursorError,
    CodeModeExecutionError,
    CodeModeHydrationError,
    CodeModeResultError,
)
from .snapshots import SandboxSnapshots
from .submissions import SUBMIT_FUNCTION_NAMES, SUBMIT_INSTRUCTIONS, SubmittedFields
from .telemetry import codemode_span

CONTROL_TOOL_NAMES = frozenset({"search_tools", "get_tool_schema", "execute_code"})
_INVALID_IDENTIFIER = re.compile(r"\W+")
_QUERY_TOKEN = re.compile(r"[a-z0-9]+")
# Builtins resolve before external functions in the sandbox, and the instructions import
# asyncio, so a tool with one of these names would be unreachable.
_BUILTIN_NAMES = frozenset(name for name in vars(builtins) if not name.startswith("_"))
_RESERVED_CALLABLE_NAMES = _BUILTIN_NAMES | {"asyncio"}
# ``submit_output_field`` called with no value (it takes ``artifact=`` then).
_NO_VALUE = object()

# Raised out of ``execute_code`` whatever the script does with them: the call cannot go on.
FATAL_HOST_ERRORS = (KediExecutionError, RunBudgetExceeded, CodeModeResultError)
# Raised out of ``execute_code`` too, but a denial stays a failed call the model can answer: it
# never ends the run ("approval denials remain failed tool calls").
DENIED_HOST_ERRORS = (ToolApprovalDenied, HookDeniedError)
# How much of a failed cell's calls its error shows in full.
_MAX_CALLS_TEXT = 1000
_RESTARTED = "The sandbox restarted, so the variables of earlier cells are gone."
# How Monty words the stop at a limit it enforces, with the measured value and the limit. A tool's
# error, or code raising MemoryError or TimeoutError itself, does not read like this.
_MONTY_LIMIT_STOP = re.compile(
    r"memory limit exceeded: \d+ bytes > \d+(?: bytes)?|(?:feed|turn) time limit exceeded: [\d.]+m?s > [\d.]+m?s"
)

CODEMODE_INSTRUCTIONS = """\
CodeMode is enabled. Application tools are available only through three control tools:

1. Call `search_tools` to browse tool names. `query` is optional; use `cursor` for another page.
2. Call `get_tool_schema` with the exact names you intend to use unless their schemas are already
   included in the preloaded application tools below. Do not guess arguments.
3. Call `execute_code` with small, task-focused Python that invokes only hydrated functions, each by
   its `callable_name`; it differs from the tool name when the name is not a Python identifier or
   is a Python keyword or builtin (`type` becomes `type_`).

The sandbox supports ordinary literals, indexing and slicing, arithmetic, comparisons, boolean
logic, if/elif/else, for/while, range/enumerate/zip, comprehensions, sorting, filtering, grouping,
f-strings, `mapping[key]`, mapping methods such as `.get()`, and helper functions.
Tool functions are async; call them with `await`. Chain dependent calls by
passing prior results directly: `user = await find_user(name="Ada")`, then
`orders = await list_orders(user_id=user["id"])`. For independent calls, first `import asyncio`, then
use `await asyncio.gather(...)`, which takes no keyword arguments here. No third-party packages, host
filesystem, environment, network, generators, or unrestricted OS access are available. Prefer direct
expressions over dynamic code.
Return only the value needed by the agent.
Treat `execute_code` calls as persistent notebook cells: assign reusable outputs to variables and
continue from those variables in later calls. Never repeat a successful application tool call merely
to inspect, reformat, or recompute its result; printing or returning a variable does not consume it.
On failure, `execute_code` returns separate `output` and `error` fields. Variables assigned before
the error are kept, unless the error says the sandbox restarted: use the captured output to locate
progress, correct the error, and continue from them.
The sandbox lasts for this run only; a later run starts with an empty sandbox.
"""
_RUN_SANDBOX = "The sandbox lasts for this run only; a later run starts with an empty sandbox."
_SNAPSHOT_SANDBOX = (
    "Every `execute_code` result carries a `snapshot_id` that names its sandbox. Pass it back as\n"
    "`snapshot_id` to continue that sandbox with its variables and definitions in place, in this run\n"
    "or a later one. A call without `snapshot_id` starts an empty sandbox. With `fork=True` the code\n"
    "runs in a copy of that sandbox, which gets a new id, and the original stays as it was: use it\n"
    "to try something you may abandon. A copy holds variables only; it does not undo what tools did.\n"
    "A result with a `snapshot_note` names a sandbox too large to save: continue it by its id in\n"
    "this run, before any other sandbox."
)
EXECUTE_CODE_DESCRIPTION = (
    "Execute one bounded Monty-compatible notebook cell using only tools previously "
    "hydrated with get_tool_schema. Variables persist across calls in this run, "
    "including those assigned before an error; continue from them instead of "
    "repeating successful application tool calls. "
    "Failures return captured output and the error in separate fields."
)
SNAPSHOT_ID_DESCRIPTION = (
    "The snapshot_id of an earlier result, to continue that sandbox. Omit it to start an empty "
    "sandbox."
)
SNAPSHOT_RESTART_DESCRIPTION = (
    "Empty the sandbox that snapshot_id names before executing this code; it keeps its id."
)
SNAPSHOT_FORK_DESCRIPTION = (
    "Run this code in a copy of the sandbox that snapshot_id names. The copy gets a new id and "
    "the original stays as it was."
)
SNAPSHOT_EXECUTE_CODE_DESCRIPTION = (
    "Execute one bounded Monty-compatible notebook cell using only tools previously "
    "hydrated with get_tool_schema. Each result names its sandbox as `snapshot_id`; pass it "
    "back to continue with that sandbox's variables, including those assigned before an "
    "error, instead of repeating successful application tool calls. A call without "
    "`snapshot_id` starts an empty sandbox. "
    "Failures return captured output and the error in separate fields."
)

ToolInvoker = Callable[[str, dict[str, Any]], Awaitable[Any]]


@dataclass
class _NestedCall:
    """A tool call that a cell's code made. ``ended``: it "ran", or it was "cut" (cancelled) while it
    ran; None: it did not begin, or failed."""

    name: str
    arguments: Mapping[str, Any]
    ended: str | None = None

    def __str__(self) -> str:
        given = ", ".join(f"{name}={value!r}" for name, value in self.arguments.items())
        return f"{self.name}({given})"


@dataclass(frozen=True, slots=True)
class CodeModeLimits:
    default_search_limit: int = 10
    max_search_limit: int = 50
    max_hydrated_tools: int = 64
    max_discovery_result_bytes: int = 256_000
    max_code_chars: int = 20_000
    max_nested_calls: int = 64
    max_concurrent_calls: int = 8
    max_tool_result_bytes: int = 256_000
    max_total_tool_result_bytes: int = 1_000_000
    max_print_bytes: int = 256_000
    max_memory_bytes: int = 256 * 1024 * 1024
    max_feed_seconds: float = 60.0
    request_timeout: float = 60.0

    def __post_init__(self) -> None:
        integer_limits = {
            "default_search_limit": self.default_search_limit,
            "max_search_limit": self.max_search_limit,
            "max_hydrated_tools": self.max_hydrated_tools,
            "max_discovery_result_bytes": self.max_discovery_result_bytes,
            "max_code_chars": self.max_code_chars,
            "max_nested_calls": self.max_nested_calls,
            "max_concurrent_calls": self.max_concurrent_calls,
            "max_tool_result_bytes": self.max_tool_result_bytes,
            "max_total_tool_result_bytes": self.max_total_tool_result_bytes,
            "max_print_bytes": self.max_print_bytes,
            "max_memory_bytes": self.max_memory_bytes,
        }
        invalid = [name for name, value in integer_limits.items() if value <= 0]
        if invalid:
            raise ValueError(f"CodeMode limits must be positive: {', '.join(invalid)}")
        if self.default_search_limit > self.max_search_limit:
            raise ValueError("default_search_limit cannot exceed max_search_limit")
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        if self.max_feed_seconds <= 0:
            raise ValueError("max_feed_seconds must be positive")


@dataclass(frozen=True, slots=True)
class CodeModeTool:
    name: str
    description: str | None
    parameters_json_schema: dict[str, Any]
    return_schema: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    sequential: bool = False
    callable_name: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise CodeModeCatalogError("CodeMode tool names cannot be empty")
        object.__setattr__(self, "callable_name", _python_identifier(self.name))

    def schema_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "callable_name": self.callable_name,
            "description": self.description,
            "parameters_json_schema": self.parameters_json_schema,
            "return_schema": self.return_schema,
        }
        if self.sequential:
            payload["sequential"] = True
        return payload

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "callable_name": self.callable_name,
            "description": self.description,
            "parameters": self.parameters_json_schema,
            "returns": self.return_schema,
            "sequential": self.sequential,
        }


class CodeModeCatalog:
    """Immutable tool snapshot with authenticated, snapshot-bound pagination."""

    def __init__(self, tools: Sequence[CodeModeTool], *, secret: bytes | None = None) -> None:
        by_name: dict[str, CodeModeTool] = {}
        by_callable_name: dict[str, CodeModeTool] = {}
        for tool in tools:
            if tool.name in CONTROL_TOOL_NAMES:
                raise CodeModeCatalogError(
                    f"Tool name {tool.name!r} is reserved while CodeMode is enabled"
                )
            if tool.name in by_name:
                raise CodeModeCatalogError(f"Duplicate CodeMode tool name: {tool.name!r}")
            previous = by_callable_name.get(tool.callable_name)
            if previous is not None:
                raise CodeModeCatalogError(
                    "CodeMode tools resolve to the same Python callable name: "
                    f"{previous.name!r} and {tool.name!r} -> {tool.callable_name!r}"
                )
            by_name[tool.name] = tool
            by_callable_name[tool.callable_name] = tool

        self._by_name = by_name
        self._by_callable_name = by_callable_name
        self._ordered_names = tuple(sorted(by_name))
        self._secret = secret or secrets.token_bytes(32)
        encoded = json.dumps(
            [by_name[name].fingerprint_payload() for name in self._ordered_names],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode()
        self.version = hashlib.sha256(encoded).hexdigest()[:20]

    @property
    def tools(self) -> Mapping[str, CodeModeTool]:
        return self._by_name

    def tool_for_callable(self, name: str) -> CodeModeTool | None:
        return self._by_callable_name.get(name)

    def search(
        self,
        *,
        query: str | None,
        limit: int | None,
        cursor: str | None,
        default_limit: int,
        max_limit: int,
    ) -> dict[str, Any]:
        offset = 0
        effective_query = _normalize_query(query)
        effective_limit = default_limit if limit is None else limit
        if cursor is not None:
            payload = self._decode_cursor(cursor)
            cursor_query = payload["query"]
            if query is not None and effective_query != cursor_query:
                raise CodeModeCursorError("CodeMode cursor belongs to another search query")
            if limit is not None and effective_limit != payload["limit"]:
                raise CodeModeCursorError("CodeMode cursor belongs to another page size")
            effective_query = cursor_query
            effective_limit = payload["limit"]
            offset = payload["offset"]

        if not isinstance(effective_limit, int) or isinstance(effective_limit, bool):
            raise CodeModeCursorError("search_tools limit must be an integer")
        if not 1 <= effective_limit <= max_limit:
            raise CodeModeCursorError(f"search_tools limit must be between 1 and {max_limit}")

        names = self._matching_names(effective_query)
        page = names[offset : offset + effective_limit]
        next_offset = offset + len(page)
        next_cursor = None
        if next_offset < len(names):
            next_cursor = self._encode_cursor(
                query=effective_query,
                limit=effective_limit,
                offset=next_offset,
            )
        return {"tool_names": page, "next_cursor": next_cursor}

    def resolve_exact(self, names: Sequence[str]) -> list[CodeModeTool]:
        if len(set(names)) != len(names):
            raise CodeModeHydrationError("get_tool_schema received duplicate tool names")
        missing = [name for name in names if name not in self._by_name]
        if missing:
            rendered = ", ".join(repr(name) for name in missing)
            raise CodeModeHydrationError(f"Unknown CodeMode tool name(s): {rendered}")
        return [self._by_name[name] for name in names]

    def _matching_names(self, query: str) -> list[str]:
        if not query:
            return list(self._ordered_names)
        scored = [
            (score, name) for name in self._ordered_names if (score := _name_score(name, query)) > 0
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [name for _, name in scored]

    def _encode_cursor(self, *, query: str, limit: int, offset: int) -> str:
        body = json.dumps(
            {
                "version": self.version,
                "query": query,
                "limit": limit,
                "offset": offset,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        signature = hmac.new(self._secret, body, hashlib.sha256).digest()[:16]
        return base64.urlsafe_b64encode(body + signature).decode().rstrip("=")

    def _decode_cursor(self, cursor: str) -> dict[str, Any]:
        try:
            padded = cursor + "=" * (-len(cursor) % 4)
            raw = base64.urlsafe_b64decode(padded.encode())
            body, signature = raw[:-16], raw[-16:]
            expected = hmac.new(self._secret, body, hashlib.sha256).digest()[:16]
            if not hmac.compare_digest(signature, expected):
                raise ValueError("signature mismatch")
            payload = json.loads(body)
            if payload["version"] != self.version:
                raise CodeModeCursorError("CodeMode cursor belongs to a stale tool catalog")
            if not isinstance(payload["query"], str):
                raise ValueError("invalid query")
            if not isinstance(payload["limit"], int) or not isinstance(payload["offset"], int):
                raise ValueError("invalid pagination")
            if payload["offset"] < 0:
                raise ValueError("invalid offset")
            return payload
        except CodeModeCursorError:
            raise
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise CodeModeCursorError("Invalid CodeMode search cursor") from exc


class CodeModeSession:
    """Per-agent-run catalog, hydration, and stateful Monty execution state."""

    def __init__(
        self,
        limits: CodeModeLimits | None = None,
        *,
        submissions: SubmittedFields | None = None,
        snapshots: SandboxSnapshots | None = None,
    ) -> None:
        self.limits = limits or CodeModeLimits()
        # The request's output fields, when code submits them (``submit_outputs``).
        self.submissions = submissions
        # Sandbox snapshots (``snapshots``): each cell names its sandbox, and a call continues
        # one by id. ``_sandbox_id`` is the snapshot the live Monty session holds.
        self.snapshots = snapshots
        self._sandbox_id: str | None = None
        # The live sandbox's state was too large to save: it exists only as the live session.
        self._unsaved = False
        self._secret = secrets.token_bytes(32)
        self._catalog = CodeModeCatalog((), secret=self._secret)
        self._hydrated: set[str] = set()
        self._pool: AsyncMonty | None = None
        self._monty_session: AsyncMontySession | None = None
        self._pool_stack = AsyncExitStack()
        self._session_stack = AsyncExitStack()
        self._execution_lock = asyncio.Lock()
        self._active_host_tasks: set[asyncio.Task[Any]] = set()

    @property
    def catalog(self) -> CodeModeCatalog:
        return self._catalog

    @property
    def hydrated_names(self) -> frozenset[str]:
        return frozenset(self._hydrated)

    def update_tools(self, tools: Sequence[CodeModeTool]) -> None:
        catalog = CodeModeCatalog(tools, secret=self._secret)
        if catalog.version == self._catalog.version:
            return
        if self.submissions is not None:
            taken = sorted(
                tool.name for tool in tools if tool.callable_name in SUBMIT_FUNCTION_NAMES
            )
            if taken:
                raise CodeModeCatalogError(
                    "submit_outputs reserves the sandbox functions submit_output_field and "
                    f"finalize; rename these tools: {', '.join(repr(name) for name in taken)}"
                )
        self._catalog = catalog
        self._hydrated.intersection_update(catalog.tools)

    def search_tools(
        self,
        *,
        query: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        with codemode_span(
            "search tools",
            "search_tools",
            {
                "kedi.codemode.catalog.size": len(self._catalog.tools),
                "kedi.codemode.search.query_provided": bool(query),
                "kedi.codemode.search.cursor_provided": cursor is not None,
            },
        ) as active:
            result = self._catalog.search(
                query=query,
                limit=limit,
                cursor=cursor,
                default_limit=self.limits.default_search_limit,
                max_limit=self.limits.max_search_limit,
            )
            bounded = self._bounded_discovery_result(result, operation="search_tools")
            active.set_attribute("kedi.codemode.search.result_count", len(result["tool_names"]))
            active.set_attribute(
                "kedi.codemode.search.has_next_page",
                result["next_cursor"] is not None,
            )
            return bounded

    def get_tool_schema(self, *, tool_names: Sequence[str]) -> dict[str, Any]:
        with codemode_span(
            "get tool schema",
            "get_tool_schema",
            {"kedi.codemode.schema.requested_count": len(tool_names)},
        ) as active:
            tools = self._catalog.resolve_exact(tool_names)
            hydrated = self._hydrated | {tool.name for tool in tools}
            if len(hydrated) > self.limits.max_hydrated_tools:
                raise CodeModeHydrationError(
                    f"CodeMode allows at most {self.limits.max_hydrated_tools} hydrated tools per run"
                )
            result = {"tools": [tool.schema_payload() for tool in tools]}
            bounded = self._bounded_discovery_result(result, operation="get_tool_schema")
            self._hydrated = hydrated
            active.set_attribute("kedi.codemode.schema.hydrated_count", len(self._hydrated))
            return bounded

    def preload_tools(self, *, tool_names: Sequence[str]) -> dict[str, Any]:
        from kedi.agent_profile.codemode import _normalize_preload_tools

        tools = self._catalog.resolve_exact(_normalize_preload_tools(tool_names))
        hydrated = self._hydrated | {tool.name for tool in tools}
        if len(hydrated) > self.limits.max_hydrated_tools:
            raise CodeModeHydrationError(
                f"CodeMode allows at most {self.limits.max_hydrated_tools} hydrated tools per run"
            )
        result = {"tools": [tool.schema_payload() for tool in tools]}
        bounded = self._bounded_discovery_result(result, operation="preload_tools")
        self._hydrated = hydrated
        return bounded

    async def execute_code(
        self,
        *,
        code: str,
        invoke: ToolInvoker,
        restart: bool = False,
        snapshot_id: str | None = None,
        fork: bool = False,
        admit: ToolResultAdmitter | None = None,
    ) -> Any:
        """Run one cell and return what the model reads.

        ``admit`` is the artifact boundary the cell's result crosses. With sandbox snapshots the
        result also names the sandbox, outside that boundary, so the id is never stored away.
        """
        if (snapshot_id is not None or fork) and self.snapshots is None:
            raise CodeModeExecutionError(
                "snapshot_id and fork need `snapshots: enabled` in `> codemode:`"
            )
        if fork and (snapshot_id is None or restart):
            raise CodeModeExecutionError(
                "fork copies the sandbox that snapshot_id names: pass snapshot_id, and not restart"
            )
        if len(code) > self.limits.max_code_chars:
            raise CodeModeExecutionError(
                f"CodeMode accepts at most {self.limits.max_code_chars} code characters"
            )
        called_tools, unawaited = self._scan_tool_calls(code)
        unhydrated = sorted(tool.name for tool in called_tools if tool.name not in self._hydrated)
        if unhydrated:
            rendered = ", ".join(repr(name) for name in unhydrated)
            raise CodeModeHydrationError(
                f"Hydrate these tools with get_tool_schema before execute_code: {rendered}"
            )
        if unawaited:
            rendered = ", ".join(f"{name} on line {line}" for name, line in unawaited)
            first = unawaited[0][0]
            raise CodeModeExecutionError(
                f"Tool functions are async, and these calls are used without await: {rendered}. "
                f"Write `result = await {first}(...)`, or pass the calls to `asyncio.gather(...)`. "
                "Nothing was executed."
            )

        hydrated_tools = [
            self._catalog.tools[name]
            for name in sorted(self._hydrated)
            if name in self._catalog.tools
        ]
        dispatch_slots = asyncio.Semaphore(self.limits.max_concurrent_calls)
        dispatch_gate = _SequentialDispatchGate()
        call_count = 0
        total_result_bytes = 0
        host_error: Exception | None = None
        # Monty can cancel callbacks before feed_run reports cancellation.
        dispatch_cancelled = False
        handoffs: list[ToolResultHandoff] = []
        # Monty starts a call when the code makes it, awaited or not. So a cell can fail before an
        # `await`, and its tools have run: the model is told of these.
        running: list[str] = []
        calls: list[_NestedCall] = []

        async def dispatch(
            tool: CodeModeTool,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            nonlocal call_count, total_result_bytes
            if args:
                raise TypeError(f"CodeMode tool {tool.name!r} accepts keyword arguments only")
            call_count += 1
            if call_count > self.limits.max_nested_calls:
                raise CodeModeBoundaryError(
                    f"CodeMode allows at most {self.limits.max_nested_calls} nested calls per execution"
                )

            nested = _NestedCall(tool.callable_name, kwargs)
            calls.append(nested)
            handoff = ToolResultHandoff()
            handoffs.append(handoff)
            with defer_tool_handoff(handoff):
                async with dispatch_slots, dispatch_gate.enter(sequential=tool.sequential):
                    # Reached only when Monty cancels a running call before the queued ones, an
                    # order its driver thread decides (test_codemode_cancellation_does_not_start_
                    # queued_tools reaches it on most runs, not all).
                    if dispatch_cancelled:  # pragma: no cover - timing of Monty's cancellation
                        raise asyncio.CancelledError
                    try:
                        result = await invoke(tool.name, kwargs)
                    except asyncio.CancelledError:
                        nested.ended = "cut"
                        raise
                    finally:
                        if handoff.sensitive and self.submissions is not None:
                            self.submissions.sensitive = True
            nested.ended = "ran"
            try:
                # Media stay with the request; the code receives their placeholders.
                jsonable, size = _json_boundary_value(sandbox_value(result, tool_name=tool.name))
                # Fatal for the call (see CodeModeResultError), so the message names the setting.
                if size > self.limits.max_tool_result_bytes:
                    total = self.limits.max_total_tool_result_bytes
                    also = (
                        f", and `max_total_tool_result_bytes` ({total} bytes for all results of "
                        "one cell)"
                        if size > total
                        else ""
                    )
                    raise CodeModeBoundaryError(
                        f"Tool {tool.name!r} returned {size} bytes, over CodeMode's limit of "
                        f"{self.limits.max_tool_result_bytes} bytes per nested result; raise "
                        f"`max_tool_result_bytes`{also} in `> codemode:` or have the tool "
                        "return less"
                    )
                total_result_bytes += size
                if total_result_bytes > self.limits.max_total_tool_result_bytes:
                    raise CodeModeBoundaryError(
                        "CodeMode nested tool results exceeded the aggregate byte budget of "
                        f"{self.limits.max_total_tool_result_bytes} bytes per execution; raise "
                        "`max_total_tool_result_bytes` in `> codemode:` or have the tools "
                        "return less"
                    )
            except Exception as exc:
                error = CodeModeResultError(
                    f"Tool {tool.name!r} executed successfully but its result could not be "
                    f"delivered to CodeMode; do not repeat the tool body: {exc}",
                )
                await handoff.fail(error, "serialization")
                raise error from exc
            return jsonable

        async def call(tool: CodeModeTool, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            nonlocal host_error, dispatch_cancelled
            task = asyncio.current_task()
            if task is not None:  # pragma: no branch - coroutine always has a running task
                self._active_host_tasks.add(task)
            running.append(tool.callable_name)
            try:
                return await dispatch(tool, args, kwargs)
            except asyncio.CancelledError:
                dispatch_cancelled = True
                raise
            except Exception as exc:
                if host_error is None or (
                    not isinstance(host_error, FATAL_HOST_ERRORS)
                    and isinstance(exc, FATAL_HOST_ERRORS)
                ):
                    host_error = exc
                raise
            finally:
                running.remove(tool.callable_name)
                if task is not None:
                    self._active_host_tasks.discard(task)

        external_lookup: dict[str, Any] = {}
        for tool in hydrated_tools:
            external_lookup[tool.callable_name] = _external_tool(tool, call)
        submissions = self.submissions
        if submissions is not None:

            def count_submission() -> None:
                nonlocal call_count, host_error
                call_count += 1
                if call_count > self.limits.max_nested_calls:
                    error = CodeModeBoundaryError(
                        f"CodeMode allows at most {self.limits.max_nested_calls} nested calls per execution"
                    )
                    host_error = host_error or error
                    raise error

            # Not tools: a rejected value or a missing field raises inside the script, as a
            # Python error the model reads in the cell's result.
            async def submit_output_field(
                name: str, value: Any = _NO_VALUE, *, artifact: Any = None
            ) -> str:
                count_submission()
                if (value is _NO_VALUE) == (artifact is None):
                    raise TypeError(
                        "submit_output_field takes a value or artifact=ref_id, exactly one"
                    )
                # Accepting a field resolves its promise; dependents run off the loop.
                if artifact is not None:
                    return await asyncio.to_thread(submissions.submit_artifact, name, artifact)
                return await asyncio.to_thread(submissions.submit, name, value)

            async def finalize() -> bool:
                count_submission()
                return submissions.finalize()

            external_lookup["submit_output_field"] = submit_output_field
            external_lookup["finalize"] = finalize

        with codemode_span(
            "execute code",
            "execute_code",
            {
                "kedi.codemode.execute.code_chars": len(code),
                "kedi.codemode.execute.restart": restart,
                "kedi.codemode.execute.hydrated_count": len(hydrated_tools),
            },
        ) as active:
            async with self._execution_lock:
                if self.snapshots is not None:
                    session = await self._enter_sandbox(
                        self.snapshots, snapshot_id, restart=restart, fork=fork
                    )
                else:
                    if restart:
                        await self.reset()
                    session = await self._get_monty_session()
                sandbox_id = self._sandbox_id
                capture = CollectString(max_bytes=self.limits.max_print_bytes)
                error: str | None = None
                accepted = False
                ended = False
                try:
                    result = await session.feed_run(
                        code,
                        external_lookup=external_lookup,
                        print_callback=capture,
                    )
                except asyncio.CancelledError:
                    dispatch_cancelled = True
                    await self._cancel_host_tasks()
                    await self.reset()
                    raise
                except (MontyError, RuntimeError) as exc:
                    # Monty's driver gives up with a bare RuntimeError, for example when a cell
                    # awaits a coroutine an earlier cell made, and finishes the checkout.
                    if not isinstance(exc, MontyError) and session.worker_pid is not None:
                        raise
                    await self._cancel_host_tasks()
                    ended = _ends_sandbox(exc, session)
                    if ended:
                        await self.reset()
                    message = str(exc) if isinstance(exc, MontyError) else f"RuntimeError: {exc}"
                    if ended:
                        note = self._restart_note(sandbox_id)
                        if fork:
                            note = f"{note} Snapshot {snapshot_id!r} is as it was."
                        message = _with_note(message, note)
                    if isinstance(host_error, FATAL_HOST_ERRORS):
                        raise host_error
                    result = None
                    error = message
                else:
                    if isinstance(host_error, FATAL_HOST_ERRORS):
                        await self._cancel_host_tasks()
                        raise host_error
                    if running:
                        # The cell ended without awaiting these calls: their results would be
                        # dropped, and nothing may run outside the cell.
                        names = ", ".join(dict.fromkeys(running))
                        await self._cancel_host_tasks()
                        result = None
                        error = (
                            f"These tool calls were not awaited and had not returned when the "
                            f"cell ended, so Kedi cancelled them: {names}. Await each call in "
                            "the cell that makes it."
                        )
                    else:
                        accepted = True
                finally:
                    # A failed script may have consumed some results, but Monty
                    # does not acknowledge individual deliveries. Report unknown.
                    for handoff in handoffs:
                        handoff.finish(accepted=accepted)
                sandbox = await self._sandbox_fields(session, sandbox_id, ended=ended)
                if submissions is not None:
                    submissions.sandbox_snapshot = sandbox.get("snapshot_id")
                if error is not None and host_error is not None:
                    # A tool failed: a failed call for the model, not a cell result. It has no
                    # fields, so the sandbox it can continue is named in the text.
                    raise CodeModeExecutionError(
                        _with_note(
                            _with_note(error, _calls_note(calls)),
                            _sandbox_text(sandbox, ended=ended),
                        )
                    ) from host_error
            active.set_attribute("kedi.codemode.execute.nested_calls", call_count)
            active.set_attribute(
                "kedi.codemode.execute.nested_result_bytes",
                total_result_bytes,
            )

        output = capture.output.rstrip("\n")
        if error is None and (unsupported := _value_without_json_form(result)) is not None:
            error = (
                f"TypeError: the cell's value contains a {unsupported}, which has no JSON form; "
                "end the cell with plain data (str, int, float, bool, None, list, dict)"
            )
        if error is not None:
            if "coroutine" in error:
                error = _with_note(error, "Tool functions are async; call them with `await`.")
            error = _with_note(error, _calls_note(calls))
        # With ``> history: enabled``, the fields this cell submitted are recorded in its
        # result, so the conversation keeps them: inline or as artifact references.
        submitted = submissions.take_records() if submissions is not None else []
        fields: dict[str, Any] | None
        if submitted:
            fields = {
                **({"output": output} if output else {}),
                **(
                    {"error": error}
                    if error is not None
                    else {"result": result}
                    if result is not None
                    else {}
                ),
                "submitted": submitted,
            }
        elif error is not None:
            fields = {"output": output, "error": error}
        elif output and result is not None:
            fields = {"output": output, "result": result}
        elif output:
            fields = {"output": output}
        else:
            fields = None
        cell = result if fields is None else fields
        admitted = cell if admit is None else await admit(cell, "execute_code")
        if self.snapshots is None:
            return admitted
        if fields is not None and (admitted is cell or admitted == cell):
            return {**fields, **sandbox}
        return {**({} if admitted is None else {"result": admitted}), **sandbox}

    async def reset(self) -> None:
        await self._session_stack.aclose()
        self._session_stack = AsyncExitStack()
        self._monty_session = None
        self._sandbox_id = None
        self._unsaved = False

    async def _enter_sandbox(
        self,
        snapshots: SandboxSnapshots,
        snapshot_id: str | None,
        *,
        restart: bool,
        fork: bool,
    ) -> AsyncMontySession:
        """The sandbox a cell runs in: the one ``snapshot_id`` names, a copy of it under a new
        id (``fork``), or a new, empty one."""
        if snapshot_id is None:
            await self.reset()
            self._sandbox_id = snapshots.new_id()
            return await self._get_monty_session()
        live = snapshot_id == self._sandbox_id and self._monty_session is not None
        if live and not restart and not fork:
            assert self._monty_session is not None
            return self._monty_session
        if live and self._unsaved:
            # No saved state to copy or to go back to: only the live session holds it.
            if fork:
                raise CodeModeExecutionError(
                    f"Snapshot {snapshot_id!r} is too large to copy: it exists only as the "
                    "sandbox of this run. Continue it without fork."
                )
            await self.reset()
            self._sandbox_id = snapshot_id
            return await self._get_monty_session()
        state = snapshots.load(snapshot_id, self._sandbox_limits)
        await self.reset()
        session = await self._get_monty_session()
        if not restart:
            try:
                await session.load_session(state)
            except (MontyError, RuntimeError) as exc:
                await self.reset()
                snapshots.discard(snapshot_id)
                raise CodeModeExecutionError(
                    f"Snapshot {snapshot_id!r} could not be restored and has expired ({exc}). "
                    "Call execute_code without snapshot_id to start an empty sandbox."
                ) from exc
        # A copy starts from the saved state, which every cell leaves equal to the live one.
        self._sandbox_id = snapshots.new_id() if fork else snapshot_id
        return session

    async def _sandbox_fields(
        self, session: AsyncMontySession, sandbox_id: str | None, *, ended: bool
    ) -> dict[str, str]:
        """Save the cell's sandbox and name it in the result; empty without snapshots."""
        snapshots = self.snapshots
        if snapshots is None:
            return {}
        assert sandbox_id is not None
        if ended:
            # Not saved: the snapshot stays at the state its last cell left.
            return {"snapshot_id": sandbox_id} if snapshots.holds(sandbox_id) else {}
        refused = snapshots.save(sandbox_id, await session.dump(), self._sandbox_limits)
        self._unsaved = refused is not None
        if refused is None:
            return {"snapshot_id": sandbox_id}
        # Too large to save, but the run's sandbox goes on as it does without snapshots.
        return {
            "snapshot_id": sandbox_id,
            "snapshot_note": f"This sandbox is not saved: {refused}. Continue it with this "
            "snapshot_id in this run. It cannot be forked, a later run cannot continue it, and "
            "starting or continuing another sandbox ends it.",
        }

    def _restart_note(self, sandbox_id: str | None) -> str:
        if self.snapshots is None:
            return _RESTARTED
        assert sandbox_id is not None
        if self.snapshots.holds(sandbox_id):
            return (
                f"The sandbox restarted: snapshot {sandbox_id!r} is back at its last saved state."
            )
        return "The sandbox restarted, so its variables are gone."

    @property
    def _sandbox_limits(self) -> tuple[int, float]:
        # A restored sandbox keeps the limits it was saved under, so a snapshot is bound to them.
        return (self.limits.max_memory_bytes, self.limits.max_feed_seconds)

    async def close(self) -> None:
        await self._cancel_host_tasks()
        await self.reset()
        await self._pool_stack.aclose()
        self._pool_stack = AsyncExitStack()
        self._pool = None

    async def _get_monty_session(self) -> AsyncMontySession:
        if self._pool is None:
            self._pool = await self._pool_stack.enter_async_context(
                AsyncMonty(request_timeout=self.limits.request_timeout)
            )
        if self._monty_session is None:
            self._monty_session = await self._session_stack.enter_async_context(
                self._pool.checkout(
                    script_name="kedi_codemode.py",
                    limits={
                        "max_memory": self.limits.max_memory_bytes,
                        "max_feed_duration_secs": self.limits.max_feed_seconds,
                    },
                )
            )
        return self._monty_session

    async def _cancel_host_tasks(self) -> None:
        current = asyncio.current_task()
        tasks = [
            task for task in self._active_host_tasks if task is not current and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _scan_tool_calls(self, code: str) -> tuple[list[CodeModeTool], list[tuple[str, int]]]:
        """Return the catalog tools the code calls and the calls whose result is used unawaited."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return [], []
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        read = frozenset(
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )
        tools: dict[str, CodeModeTool] = {}
        unawaited: list[tuple[str, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                tool = self._catalog.tool_for_callable(node.func.id)
                if tool is not None:
                    tools[tool.name] = tool
                    if _used_without_await(node, parents, read):
                        unawaited.append((tool.callable_name, node.lineno))
                elif (
                    self.submissions is not None
                    and node.func.id in SUBMIT_FUNCTION_NAMES
                    and _used_without_await(node, parents, read)
                ):
                    unawaited.append((node.func.id, node.lineno))
        return list(tools.values()), sorted(unawaited, key=lambda item: item[1])

    def _bounded_discovery_result(
        self,
        result: dict[str, Any],
        *,
        operation: str,
    ) -> dict[str, Any]:
        jsonable, size = _json_boundary_value(result)
        if size > self.limits.max_discovery_result_bytes:
            raise CodeModeBoundaryError(
                f"{operation} returned {size} bytes; CodeMode allows "
                f"{self.limits.max_discovery_result_bytes} discovery bytes"
            )
        return jsonable


def _sandbox_text(sandbox: Mapping[str, str], *, ended: bool) -> str:
    """What a failed call says about its sandbox; a restart note already names the snapshot."""
    if "snapshot_id" in sandbox and not ended:
        kept = (
            "Variables assigned before the error are kept: continue with snapshot_id "
            f"{sandbox['snapshot_id']!r}."
        )
        return _with_note(kept, sandbox.get("snapshot_note", ""))
    return ""


def _with_note(error: str, note: str) -> str:
    """``error`` with ``note`` after it as a sentence of its own."""
    if not note:
        return error
    return f"{error if error.endswith(('.', '!', '?')) else f'{error}.'} {note}"


def _ends_sandbox(exc: Exception, session: AsyncMontySession) -> bool:
    """Whether the sandbox cannot be fed again after ``exc``.

    A crash, or a delivered value over the memory limit, leaves no worker. A script stopped at
    its memory or time limit keeps one, but Monty stops it mid-operation and does not vouch
    for its heap afterwards.
    """
    if isinstance(exc, MontyCrashedError) or session.worker_pid is None:
        return True
    stopped = exc.exception() if isinstance(exc, MontyRuntimeError) else None
    return isinstance(stopped, (MemoryError, TimeoutError)) and bool(
        _MONTY_LIMIT_STOP.fullmatch(str(stopped))
    )


def _external_tool(
    tool: CodeModeTool,
    call: Callable[[CodeModeTool, tuple[Any, ...], dict[str, Any]], Awaitable[Any]],
) -> Callable[..., Awaitable[Any]]:
    async def invoke(*args: Any, **kwargs: Any) -> Any:
        return await call(tool, args, kwargs)

    invoke.__name__ = tool.callable_name
    invoke.__doc__ = tool.description
    return invoke


def codemode_instructions(
    preloaded_tools: Sequence[Mapping[str, Any]] = (),
    *,
    submit_outputs: bool = False,
    snapshots: bool = False,
) -> str:
    instructions = CODEMODE_INSTRUCTIONS
    if snapshots:
        instructions = instructions.replace(_RUN_SANDBOX, _SNAPSHOT_SANDBOX)
    if submit_outputs:
        instructions = f"{instructions.rstrip()}\n\n{SUBMIT_INSTRUCTIONS}"
    if not preloaded_tools:
        return instructions
    payload = json.dumps(
        {"tools": list(preloaded_tools)},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return (
        f"{instructions.rstrip()}\n\n"
        "Preloaded application tools are already hydrated. Call them directly from `execute_code` "
        "using each `callable_name`; do not call `get_tool_schema` for them again. Their exact "
        f"schemas are:\n{payload}\n"
    )


def _value_without_json_form(value: Any) -> str | None:
    """The type name of a part of a cell's value that has no JSON form, or ``None``.

    The cell's value becomes the tool result the model reads; a value the adapter cannot
    serialize, such as a class like ``int``, would otherwise end the whole run.
    """
    found: list[str] = []

    def unsupported(item: Any) -> Any:
        found.append("class" if isinstance(item, type) else type(item).__name__)
        raise TypeError(found[-1])

    try:
        to_jsonable_python(value, fallback=unsupported)
    except (TypeError, ValueError):
        return found[0] if found else type(value).__name__
    return None


def _json_boundary_value(value: Any) -> tuple[Any, int]:
    def unsupported(item: Any) -> Any:
        raise TypeError(f"unsupported value {type(item).__name__}")

    try:
        jsonable = to_jsonable_python(value, fallback=unsupported)
        encoded = json.dumps(
            jsonable,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    except (TypeError, ValueError) as exc:
        raise CodeModeBoundaryError(
            "Nested tool results must be JSON-compatible before entering CodeMode"
        ) from exc
    return jsonable, len(encoded)


def _used_without_await(
    call: ast.Call, parents: dict[ast.AST, ast.AST], read: frozenset[str]
) -> bool:
    """Whether a tool call's coroutine is consumed directly instead of being awaited.

    Assignments, containers and ``asyncio`` helpers are allowed: the coroutine may be awaited
    later in the cell. Discarding it, using it as a value, or assigning it only to names the
    cell never reads is not: no later cell can await it. ``read`` holds the names the cell reads.
    """
    parent = parents[call]
    if isinstance(parent, ast.keyword):
        parent = parents[parent]
    if isinstance(parent, ast.Call):
        return (
            call is not parent.func
            and isinstance(parent.func, ast.Name)
            and parent.func.id in _BUILTIN_NAMES
        )
    if isinstance(parent, (ast.Subscript, ast.Attribute)):
        return parent.value is call
    if isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)):
        return parent.iter is call
    if isinstance(parent, (ast.If, ast.While, ast.IfExp, ast.Assert)):
        return parent.test is call
    if isinstance(parent, (ast.Assign, ast.AnnAssign, *_CONTAINERS)):
        return _kept_unread(call, parents, read)
    return isinstance(
        parent, (ast.Expr, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare, ast.FormattedValue)
    )


_CONTAINERS = (
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.DictComp,
    ast.Starred,
)


def _kept_unread(call: ast.Call, parents: dict[ast.AST, ast.AST], read: frozenset[str]) -> bool:
    """Whether ``call``'s coroutine, alone or in containers, is assigned only to names the cell
    never reads. Subscript and attribute targets may be read through their object: allowed."""

    node: ast.AST = call
    parent = parents.get(node)
    while isinstance(parent, _CONTAINERS):
        node, parent = parent, parents.get(parent)
    if not isinstance(parent, (ast.Assign, ast.AnnAssign)) or parent.value is not node:
        return False
    names: list[str] = []
    for target in parent.targets if isinstance(parent, ast.Assign) else [parent.target]:
        found = _target_names(target)
        if found is None:
            return False
        names.extend(found)
    return not read.intersection(names)


def _target_names(target: ast.expr) -> list[str] | None:
    """The plain names an assignment target binds, or ``None`` when it stores elsewhere."""

    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for element in target.elts:
            found = _target_names(element)
            if found is None:
                return None
            names.extend(found)
        return names
    return None


def _calls_note(calls: Sequence[_NestedCall]) -> str:
    """What a failed cell had done: the model would repeat it, or take it for not done."""
    ran, cut = (_calls_text([c for c in calls if c.ended == ended]) for ended in ("ran", "cut"))
    note = ""
    if ran:
        note = (
            f"These calls already ran in this execution: {ran}; do not repeat them unless that is "
            "intended."
        )
    if cut:
        cut = f"These were cancelled while they ran, and may have done their work: {cut}."
    return f"{note} {cut}".strip()


def _calls_text(calls: Sequence[_NestedCall]) -> str:
    """The calls, or how many of each tool where they are long."""
    text = ", ".join(map(str, calls))
    if len(text) <= _MAX_CALLS_TEXT:
        return text
    counts = Counter(call.name for call in calls)
    return ", ".join(f"{name} ({count} calls)" for name, count in counts.items())


def _python_identifier(name: str) -> str:
    candidate = _INVALID_IDENTIFIER.sub("_", name)
    if candidate and candidate[0].isdigit():
        candidate = f"_{candidate}"
    if keyword.iskeyword(candidate) or candidate in _RESERVED_CALLABLE_NAMES:
        candidate = f"{candidate}_"
    return candidate or "_"


def _normalize_query(query: str | None) -> str:
    return " ".join(_QUERY_TOKEN.findall((query or "").casefold()))


def _name_score(name: str, query: str) -> int:
    normalized_name = " ".join(_QUERY_TOKEN.findall(name.casefold()))
    if normalized_name == query:
        return 100
    name_tokens = normalized_name.split()
    query_tokens = query.split()
    if not query_tokens:
        return 1
    if all(token in name_tokens for token in query_tokens):
        return 80
    if normalized_name.startswith(query):
        return 60
    if query in normalized_name:
        return 40
    overlap = sum(1 for token in query_tokens if any(token in part for part in name_tokens))
    return overlap * 10
