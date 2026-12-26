from __future__ import annotations

import ast
import builtins
import dataclasses
import inspect
import operator
import symtable
import typing
from collections.abc import Generator
from contextlib import contextmanager, suppress
from functools import reduce
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, TypeVar, cast

import typing_extensions
from pydantic import BaseModel, Field, create_model

from .. import media
from ..promise import KediPromise, force
from .debug import ExecutorDebugEvent, ExecutorDebugExporter
from .turns import WorkerTurns

if TYPE_CHECKING:
    from ..core import KediRuntime
    from ..lang.compiler.environment import KediEnv

_Env = TypeVar("_Env", bound="dict[str, Any]")

_REFERENCE_KEY = "__kedi_playground_ref__"
_LEGACY_REFERENCE_KEY = "__kedi_pyodide_ref__"
_PROCEDURE_KEY = "__kedi_playground_procedure__"
# A worker-owned callable: its reference handle, name, docstring and parameters (#362).
_FUNCTION_KEY = "__kedi_playground_function__"
# The worker raises this type when a procedure call it made failed on the host.
_PROCEDURE_ERROR = "KediProcedureError"


class PlaygroundBridge(Protocol):
    """Synchronous transport for a playground-owned Python worker.

    ``request`` sends one message and returns the worker's next message. Kedi procedures
    reach the worker as ``{"__kedi_playground_procedure__": name}``. When worker code calls
    one, the worker answers with ``{"call": {"procedure", "args", "kwargs"}}`` instead of a
    result and waits. The executor runs the procedure and replies with a
    ``procedure_result`` request. Python that the procedure runs meanwhile, or another line of
    the program, arrives at the worker as nested requests, which it answers before the
    procedure result. The executor sends one message at a time, and a procedure result only
    when the call it belongs to is the innermost one.

    A worker-owned callable reaches Kedi as ``{"__kedi_playground_function__": {"handle",
    "name", "doc", "parameters", "returns"}}`` and becomes a Python function of that
    signature, so it works as a `> use:` tool. Calling it sends a ``call_function`` request
    with ``function`` (its reference), ``args`` and ``kwargs``.
    """

    def request(self, payload: Mapping[str, Any], *, timeout: float) -> Mapping[str, Any]: ...


@dataclasses.dataclass(frozen=True)
class PlaygroundReference:
    """Opaque reference to a Python object owned by a playground worker."""

    handle: str


class PlaygroundExecutor:
    """Execute user-authored Python through a playground bridge worker."""

    def __init__(
        self,
        bridge: PlaygroundBridge,
        *,
        timeout: float = 60,
        debug_exporter: ExecutorDebugExporter | None = None,
    ) -> None:
        self._bridge = bridge
        self._timeout = timeout
        self._stdout: list[str] = []
        self._turns = WorkerTurns(self._drop_call)
        self.debug_exporter = debug_exporter

    def set_debug_exporter(self, exporter: ExecutorDebugExporter | None) -> None:
        self.debug_exporter = exporter

    def drain_stdout(self) -> str:
        output = "".join(self._stdout)
        self._stdout.clear()
        return output

    def evaluate_inline(
        self,
        rt: KediRuntime,
        code: str,
        local_env: dict[str, Any],
    ) -> Any:
        return self._execute(rt, "evaluate_inline", code, local_env)

    def execute_block(
        self,
        rt: KediRuntime,
        code: str,
        local_env: dict[str, Any],
    ) -> Any:
        return self._execute(rt, "execute_block", code, local_env)

    def execute_side_effects(
        self,
        rt: KediRuntime,
        code: str,
        env_map: dict[str, Any],
        *,
        kedi_line_offset: int = 0,
    ) -> None:
        self._execute(
            rt,
            "execute_side_effects",
            code,
            env_map,
            kedi_line_offset=kedi_line_offset,
        )

    def execute_prelude(self, rt: KediRuntime, code: str) -> dict[str, Any]:
        from ..lang.compiler.environment import build_python_env

        referenced = _referenced_names(code, "execute_prelude")
        with self._turn(referenced, lambda: build_python_env(rt, {})) as execution_env:
            response = self._request(
                rt,
                "execute_prelude",
                code,
                execution_env,
                referenced,
                sync_names=_prelude_names(code),
            )
        return _response_env(response, self._functions(rt))

    def execute_prelude_incremental(
        self,
        rt: KediRuntime,
        code: str,
        env: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Execute a fragment prelude in the bridge's persistent namespace."""
        from ..lang.compiler.environment import (
            build_python_env,
            validate_owned_value,
            write_owned_value,
        )

        referenced = _referenced_names(code, "execute_prelude")
        assigned = _prelude_names(code)
        sync_names: list[str] = list(dict.fromkeys([*(env or {}), *assigned]))
        with self._turn(referenced, lambda: build_python_env(rt, {})) as execution_env:
            owners = execution_env.binding_owners()
            response = self._request(
                rt,
                "execute_prelude",
                code,
                execution_env,
                referenced,
                sync_names=sync_names,
            )
            namespace = _response_env(response, self._functions(rt))
            # Kedi variables stay Kedi's: the fragment's assignments to them are written back
            # under their type contracts, all or nothing, and do not enter the prelude namespace.
            validated = [
                (
                    owners[name],
                    name,
                    validate_owned_value(rt, owners[name], name, namespace[name], execution_env),
                )
                for name in assigned
                if name in owners and name in namespace
            ]
            for owner, name, value in validated:
                write_owned_value(owner, name, value)
        return {name: value for name, value in namespace.items() if name not in owners}

    def create_dynamic_function(
        self,
        name: str,
        params: list[str],
        body: Callable[..., Any],
        defaults: dict[str, Any] | None = None,
    ) -> Callable[..., Any]:
        defaults = defaults or {}
        signature = inspect.Signature(
            [
                inspect.Parameter(
                    param,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=defaults.get(param, inspect.Parameter.empty),
                )
                for param in params
            ]
        )

        def implementation(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return body(**bound.arguments)

        # TODO: Carry original function signature (needs to be tested)
        # The return annotation is not carried over, take care of it separately
        implementation.__name__ = name
        setattr(implementation, "__signature__", signature)
        return implementation

    def evaluate_type_expression(
        self,
        rt: KediRuntime,
        code: str,
        env: dict[str, Any],
    ) -> Any:
        referenced = _referenced_names(code, "evaluate_type_expression")
        with self._turn(referenced, lambda: env):
            response = self._request(
                rt, "evaluate_type_expression", code, env, referenced, sync_names=[]
            )
        if "result" in response:
            return _decode_bridge_value(response["result"])
        descriptor = response.get("type")
        if not isinstance(descriptor, dict):
            raise TypeError("Playground expression did not return a value or type descriptor")
        return _decode_type_descriptor(descriptor)

    def _execute(
        self,
        rt: KediRuntime,
        action: str,
        code: str,
        target: dict[str, Any],
        *,
        kedi_line_offset: int = 0,
    ) -> Any:
        self._emit_debug("execution_started", action, code=code, local_env=target)
        try:
            from ..lang.compiler.environment import (
                build_python_env,
                validate_owned_value,
                write_owned_value,
            )

            referenced = _referenced_names(code, action)
            with self._turn(referenced, lambda: build_python_env(rt, target)) as execution_env:
                owners = execution_env.binding_owners()
                sent = {name: dict.__getitem__(execution_env, name) for name in owners}
                response = self._request(
                    rt,
                    action,
                    code,
                    execution_env,
                    referenced,
                    kedi_line_offset=kedi_line_offset,
                )
                updates = _response_env(response, self._functions(rt))
                for name in owners.keys() & updates.keys():
                    _refuse_overwriting(code, name, updates[name], sent[name], owners[name])
                validated = [
                    (
                        owner,
                        name,
                        validate_owned_value(rt, owner, name, updates[name], target),
                    )
                    for name, owner in owners.items()
                    if name in updates
                ]
                for owner, name, value in validated:
                    write_owned_value(owner, name, value)
            result = _decode_bridge_value(response.get("result"), self._functions(rt))
        except Exception as exc:
            self._emit_debug(
                "execution_failed",
                action,
                code=code,
                local_env=target,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise
        self._emit_debug(
            "execution_completed",
            action,
            code=code,
            local_env=target,
            output=result,
        )
        return result

    @contextmanager
    def _turn(self, referenced: set[str], build: Callable[[], _Env]) -> Generator[_Env, None, None]:
        """The worker's turn, with the program's values as they are then.

        Answers that the code refers to are waited for before it: the request that still works on
        one may need the worker for its own tools.
        """
        while True:
            with self._turns.turn():
                env = build()
                coming = [
                    value
                    for name, value in env.items()
                    if name in referenced and not _is_here(value)
                ]
                if not coming:
                    yield env
                    return
            for answer in coming:
                force(answer)

    def _request(
        self,
        rt: KediRuntime,
        action: str,
        code: str,
        env: dict[str, Any],
        referenced: set[str],
        *,
        kedi_line_offset: int = 0,
        sync_names: list[str] | None = None,
    ) -> Mapping[str, Any]:
        """Run ``code`` in the worker. Only within a turn.

        ``sync_names`` come back if the code changed them; without it, the program's own values
        do. One that is not sent, such as an answer the code does not refer to, comes back only
        if the code assigns it: the worker may still hold an older value under that name.
        """
        procedures = _visible_procedures(rt, env)
        values = _serialize_env(env, referenced, procedures)
        if sync_names is None:
            given = {*values, *_prelude_names(code)}
            sync_names = [name for name in cast("KediEnv", env).binding_owners() if name in given]
        payload = {
            "operation": "python",
            "action": action,
            "code": code,
            "env": values,
            "syncNames": sync_names,
            "kediLineOffset": kedi_line_offset,
        }
        return self._send(payload, procedures)

    def _call_function(
        self, rt: KediRuntime, handle: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        """Call the worker-owned callable ``handle`` and return its decoded result."""
        from ..lang.compiler.environment import build_python_env

        # The module's Python names come back when the call changed them, as after a block,
        # so a tool that updates module state leaves it updated for later cells.
        prelude = rt._prelude_env if rt._prelude_env is not None else {}
        payload = {
            "operation": "python",
            "action": "call_function",
            "code": "",
            "env": {},
            "syncNames": list(prelude),
            "function": {_REFERENCE_KEY: handle},
            "args": _json_value(list(args)),
            "kwargs": _json_value(kwargs),
        }
        with self._turns.turn():
            # The callable may call Kedi procedures back, as the module's Python can.
            procedures = _visible_procedures(rt, build_python_env(rt, {}))
            response = self._send(payload, procedures)
            updates = _response_env(response, self._functions(rt))
            prelude.update({name: value for name, value in updates.items() if name in prelude})
        return _decode_bridge_value(response.get("result"), self._functions(rt))

    def _functions(self, rt: KediRuntime) -> Callable[[Mapping[str, Any]], Callable[..., Any]]:
        """Bind the worker-owned callables a response names to this executor and ``rt``."""
        return lambda payload: _worker_function(self, rt, payload)

    def _send(
        self, payload: Mapping[str, Any], procedures: Mapping[str, Callable[..., Any]]
    ) -> Mapping[str, Any]:
        response = self._exchange(payload)
        failure: Exception | None = None
        while "call" in response:
            wait = self._turns.leave()
            try:
                reply, error = _call_procedure(procedures, response["call"])
                self._turns.resume(wait)
            except BaseException:
                self._turns.abandon(wait)
                raise
            failure = error or failure
            response = self._exchange({"operation": "procedure_result", **reply})
        if response.get("ok") is not True:
            error_type = response.get("errorType") or "PythonError"
            if failure is not None and error_type == _PROCEDURE_ERROR:
                # The worker did not handle the failed call: surface the Kedi error itself.
                raise failure
            message = response.get("error") or "Playground execution failed"
            raise RuntimeError(f"{error_type}: {message}")
        return response

    def _drop_call(self) -> None:
        """Fail the worker's innermost procedure call: its line has gone on without the answer."""
        reply = {
            "operation": "procedure_result",
            "ok": False,
            "errorType": "RuntimeError",
            "error": "The program no longer waits for this procedure",
        }
        with suppress(Exception):  # a worker that is gone says so at the next request
            while "call" in self._exchange(reply):
                pass

    def _exchange(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            response = self._bridge.request(payload, timeout=self._timeout)
        except BaseException as error:
            self._turns.lose(error)
            raise
        if not isinstance(response, Mapping):
            raise TypeError("Playground bridge response must be an object")
        stdout = response.get("stdout", "")
        if not isinstance(stdout, str):
            raise TypeError("Playground bridge stdout must be a string")
        if stdout:
            self._stdout.append(stdout)
        return response

    def _emit_debug(self, event: str, step: str, **payload: Any) -> None:
        if self.debug_exporter is None:
            return
        self.debug_exporter.export(
            ExecutorDebugEvent.create(
                event,
                executor=type(self).__name__,
                step=step,
                **payload,
            )
        )


def _referenced_names(code: str, action: str) -> set[str]:
    """Names whose value ``code`` needs; ``x += y`` needs that of ``x``."""
    tree = ast.parse(code, mode="eval" if action == "evaluate_type_expression" else "exec")
    augmented = _augmented(tree)
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and (not isinstance(node.ctx, ast.Store) or node in augmented)
    }


def _assigned_names(code: str) -> set[str]:
    """Names that ``code`` binds to another value; ``x += y`` can change that of ``x`` in place."""
    tree = ast.parse(code)
    augmented = _augmented(tree)
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node not in augmented
    }


def _augmented(tree: ast.AST) -> set[ast.AST]:
    return {node.target for node in ast.walk(tree) if isinstance(node, ast.AugAssign)}


def _refuse_overwriting(code: str, name: str, value: Any, sent: Any, owner: dict[str, Any]) -> None:
    """Raise if ``code`` changed a list or dict in place that got another value meanwhile.

    The worker had a copy from before, and writing that back would undo the other change. A name
    that the code binds anew keeps the last value written, as it does in one process.
    """
    current = dict.get(owner, name)
    if (
        current is sent
        or not isinstance(value, (list, dict))
        or name in _assigned_names(code)
        # An answer that is still to come is another value.
        or (_is_here(current) and force(current) == force(sent))
    ):
        return
    raise RuntimeError(
        f"{name!r} got another value before this Python was done, and its own change to "
        f"{name!r} would overwrite that. If the Python calls a procedure, take the result "
        f"first and change {name!r} in a line of its own"
    )


def _is_here(value: Any) -> bool:
    return not isinstance(value, KediPromise) or value.is_resolved()


def _prelude_names(code: str) -> list[str]:
    """Names that code, such as a prelude, binds at module level, including ``global`` writes in
    its functions."""
    names: dict[str, None] = {}
    pending = [symtable.symtable(code, "<kedi-playground:prelude>", "exec")]
    while pending:
        table = pending.pop()
        top = table.get_type() == "module"
        for symbol in table.get_symbols():
            binds = symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
            if binds and (top or symbol.is_declared_global()):
                names[symbol.get_name()] = None
        pending.extend(table.get_children())
    return list(names)


def _visible_procedures(rt: KediRuntime, env: Mapping[str, Any]) -> dict[str, Callable[..., Any]]:
    """Return the Python-facing wrappers of the procedures that ``env`` exposes.

    ``build_python_env`` installs one wrapper per procedure in scope unless a Kedi binding
    of the same name shadows it.
    """
    from ..lang.compiler.environment import KediEnv

    if not isinstance(env, KediEnv):
        return {}
    bound = env.binding_owners()
    return {
        name: dict.__getitem__(env, name)
        for name in rt._procedures
        if name not in bound and dict.__contains__(env, name)
    }


def _call_procedure(
    procedures: Mapping[str, Callable[..., Any]],
    call: Any,
) -> tuple[dict[str, Any], Exception | None]:
    """Run a procedure call made by worker code and encode its result for the worker."""
    if not isinstance(call, Mapping):
        raise TypeError("Playground procedure call must be an object")
    name = call.get("procedure")
    args = call.get("args", [])
    kwargs = call.get("kwargs", {})
    if not isinstance(name, str) or not isinstance(args, list) or not isinstance(kwargs, dict):
        raise TypeError("Playground procedure call needs a name, an args list and a kwargs object")
    try:
        if name not in procedures:
            raise NameError(f"Kedi procedure {name!r} is not available here")
        value = procedures[name](*_decode_bridge_value(args), **_decode_bridge_value(kwargs))
        return {"ok": True, "result": _json_value(force(value))}, None
    except Exception as exc:  # noqa: BLE001 - reported to the playground as an error reply
        return {"ok": False, "errorType": type(exc).__name__, "error": str(exc)}, exc


def _serialize_env(
    env: Mapping[str, Any],
    referenced: set[str],
    procedures: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in env.items():
        if name == "__builtins__":
            continue
        if procedures is not None and name in procedures:
            result[name] = {_PROCEDURE_KEY: name}
            continue
        if _is_worker_builtin(name, value):
            continue
        if isinstance(value, KediPromise):
            if name not in referenced:
                continue
            value = force(value)
        try:
            result[name] = _json_value(value)
        except TypeError:
            if name in referenced:
                raise TypeError(
                    f"Python value {name!r} cannot cross the playground bridge"
                ) from None
    return result


def _is_worker_builtin(name: str, value: Any) -> bool:
    if any(value is module for module in (builtins, typing, typing_extensions)):
        return name in {"builtins", "typing", "typing_extensions"}
    for module in (builtins, typing, typing_extensions):
        if getattr(module, name, object()) is value:
            return True
    return False


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, PlaygroundReference):
        return {_REFERENCE_KEY: value.handle}
    reference = getattr(value, "__kedi_playground_reference__", None)
    if isinstance(reference, PlaygroundReference):
        # A worker-owned callable goes back as the object the worker holds.
        return {_REFERENCE_KEY: reference.handle}
    if isinstance(value, media.Media):
        return media.to_bridge(value)
    if isinstance(value, BaseModel):
        return _json_value(value.model_dump(mode="json"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_value(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Playground bridge mappings require string keys")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_value(item) for item in value]
    raise TypeError(f"Unsupported playground bridge value: {type(value).__name__}")


def _response_env(
    response: Mapping[str, Any],
    functions: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    value = response.get("env", {})
    if not isinstance(value, dict) or not all(isinstance(name, str) for name in value):
        raise TypeError("Playground response env must be an object")
    return {name: _decode_bridge_value(item, functions) for name, item in value.items()}


def _decode_bridge_value(
    value: Any, functions: Callable[[Mapping[str, Any]], Any] | None = None
) -> Any:
    """Decode a worker value. ``functions`` binds worker-owned callables; without it they stay
    opaque references."""
    if isinstance(value, list):
        return [_decode_bridge_value(item, functions) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {_FUNCTION_KEY}:
        payload = value[_FUNCTION_KEY]
        if not isinstance(payload, dict) or not isinstance(payload.get("handle"), str):
            raise TypeError("Playground function needs a string handle")
        return PlaygroundReference(payload["handle"]) if functions is None else functions(payload)
    if set(value) in ({_REFERENCE_KEY}, {_LEGACY_REFERENCE_KEY}):
        handle = value.get(_REFERENCE_KEY, value.get(_LEGACY_REFERENCE_KEY))
        if not isinstance(handle, str):
            raise TypeError("Playground reference handle must be a string")
        return PlaygroundReference(handle)
    if set(value) == {media.BRIDGE_KEY}:
        return media.from_bridge(value[media.BRIDGE_KEY])
    return {name: _decode_bridge_value(item, functions) for name, item in value.items()}


class _WorkerDefault:
    """A default the worker holds but cannot send: the call leaves the argument out."""

    def __repr__(self) -> str:
        return "<worker default>"


_WORKER_DEFAULT = _WorkerDefault()


def _worker_function(
    executor: PlaygroundExecutor, rt: KediRuntime, payload: Mapping[str, Any]
) -> Callable[..., Any]:
    """A Python function standing for a worker-owned callable, with its signature (#362).

    It is a plain function, so Kedi reads its tool schema as it does for local Python.
    """
    handle = cast(str, payload["handle"])
    raw_parameters = payload.get("parameters")
    if raw_parameters is None:
        # The worker could not read a signature: any arguments go through.
        parameters = [
            inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL),
            inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
        ]
    else:
        parameters = [_worker_parameter(item) for item in raw_parameters]
    returns = _worker_annotation(payload.get("returns"))
    signature = inspect.Signature(parameters, return_annotation=returns)

    def function(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        positional: list[Any] = []
        named: dict[str, Any] = {}
        for parameter in signature.parameters.values():
            if parameter.name not in bound.arguments:
                continue
            value = bound.arguments[parameter.name]
            if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                positional.extend(value)
            elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
                named.update(value)
            elif value is _WORKER_DEFAULT:
                continue
            elif parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
                positional.append(value)
            else:
                named[parameter.name] = value
        return executor._call_function(rt, handle, tuple(positional), named)

    name = payload.get("name")
    function.__name__ = function.__qualname__ = name if isinstance(name, str) else "function"
    doc = payload.get("doc")
    function.__doc__ = doc if isinstance(doc, str) else None
    setattr(function, "__signature__", signature)
    function.__annotations__ = {
        parameter.name: parameter.annotation
        for parameter in parameters
        if parameter.annotation is not inspect.Parameter.empty
    } | ({"return": returns} if returns is not inspect.Signature.empty else {})
    setattr(function, "__kedi_playground_reference__", PlaygroundReference(handle))
    return function


def _worker_parameter(item: Any) -> inspect.Parameter:
    if not isinstance(item, dict) or not isinstance(item.get("name"), str):
        raise TypeError("Playground function parameters need a name")
    kind = getattr(inspect.Parameter, str(item.get("kind")), None)
    if not isinstance(kind, inspect._ParameterKind):
        raise TypeError(f"Unknown playground parameter kind: {item.get('kind')!r}")
    default: Any = inspect.Parameter.empty
    if item.get("hasDefault"):
        default = item["default"] if "default" in item else _WORKER_DEFAULT
    return inspect.Parameter(
        item["name"], kind, default=default, annotation=_worker_annotation(item.get("annotation"))
    )


def _worker_annotation(descriptor: Any) -> Any:
    """The type a worker descriptor names; one Kedi cannot decode is left unannotated."""
    if not isinstance(descriptor, dict):
        return inspect.Parameter.empty
    try:
        return _decode_type_descriptor(descriptor)
    except TypeError:
        return inspect.Parameter.empty


def _decode_type_descriptor(descriptor: Mapping[str, Any]) -> Any:
    kind = descriptor.get("kind")
    if kind == "none":
        return type(None)
    if kind == "builtin":
        name = descriptor.get("name")
        value = getattr(builtins, name, None) if isinstance(name, str) else None
        if not isinstance(value, type):
            raise TypeError(f"Unknown playground builtin type: {name!r}")
        return value
    if kind == "typing":
        name = descriptor.get("name")
        value = getattr(typing, name, None) if isinstance(name, str) else None
        if value is None:
            raise TypeError(f"Unknown playground typing type: {name!r}")
        return value
    if kind == "generic":
        origin = _decode_type_descriptor(_descriptor_mapping(descriptor, "origin"))
        args = tuple(
            _decode_type_descriptor(_require_mapping(item, "generic argument"))
            for item in _descriptor_list(descriptor, "args")
        )
        return origin[args[0]] if len(args) == 1 else origin[args]
    if kind == "union":
        args = [
            _decode_type_descriptor(_require_mapping(item, "union argument"))
            for item in _descriptor_list(descriptor, "args")
        ]
        if not args:
            raise TypeError("Playground union type requires at least one argument")
        return reduce(operator.or_, args)
    if kind == "literal":
        values = tuple(_descriptor_list(descriptor, "values"))
        return cast(Any, typing.Literal)[values]
    if kind == "pydantic_model":
        return _decode_pydantic_model(descriptor)
    if kind == "media":
        name = descriptor.get("name")
        media_type = media.bridge_type(name) if isinstance(name, str) else None
        if media_type is None:
            raise TypeError(f"Unknown playground media type: {name!r}")
        return media_type
    raise TypeError(f"Unsupported playground type descriptor: {kind!r}")


def _decode_pydantic_model(descriptor: Mapping[str, Any]) -> type[BaseModel]:
    name = descriptor.get("name")
    if not isinstance(name, str) or not name:
        raise TypeError("Playground Pydantic model name must be a non-empty string")
    fields: dict[str, tuple[Any, Any]] = {}
    for item in _descriptor_list(descriptor, "fields"):
        field = _require_mapping(item, "Pydantic model field")
        field_name = field.get("name")
        if not isinstance(field_name, str) or not field_name:
            raise TypeError("Playground Pydantic field name must be a non-empty string")
        annotation = _decode_type_descriptor(_descriptor_mapping(field, "annotation"))
        required = field.get("required")
        if not isinstance(required, bool):
            raise TypeError("Playground Pydantic field required flag must be a boolean")
        field_kwargs: dict[str, Any] = {}
        description = field.get("description")
        if isinstance(description, str) and description:
            field_kwargs["description"] = description
        examples = field.get("examples")
        if isinstance(examples, list):
            field_kwargs["examples"] = examples
        default = ... if required else field.get("default")
        fields[field_name] = (annotation, Field(default, **field_kwargs))
    factory = cast(Callable[..., type[BaseModel]], create_model)
    return factory(name, **fields)


def _descriptor_mapping(descriptor: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return _require_mapping(descriptor.get(name), name)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"Playground {name} must be an object")
    return value


def _descriptor_list(descriptor: Mapping[str, Any], name: str) -> list[Any]:
    value = descriptor.get(name)
    if not isinstance(value, list):
        raise TypeError(f"Playground type descriptor {name} must be a list")
    return value


__all__ = ["PlaygroundBridge", "PlaygroundExecutor", "PlaygroundReference"]
