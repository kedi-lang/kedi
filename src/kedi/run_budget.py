from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from threading import Lock
from typing import Generator, Literal

from kedi.directive_values import BUDGET_REQUIREMENTS
from kedi.errors import KediExecutionError

BudgetDimension = Literal["request", "tool_attempt", "input_token"]
_LIMITS: dict[BudgetDimension, str] = {
    "request": "request_limit",
    "tool_attempt": "tool_attempt_limit",
    "input_token": "input_token_limit",
}


@dataclass(frozen=True, slots=True)
class RunBudget:
    request_limit: int | None = None
    tool_attempt_limit: int | None = None
    input_token_limit: int | None = None

    def __post_init__(self) -> None:
        for dimension, name in _LIMITS.items():
            value = self.limit(dimension)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")

    def limit(self, dimension: BudgetDimension) -> int | None:
        return getattr(self, _LIMITS[dimension])

    def overlay(self, other: RunBudget) -> RunBudget:
        written = {
            name: limit
            for dimension, name in _LIMITS.items()
            if (limit := other.limit(dimension)) is not None
        }
        return replace(self, **written)


class RunBudgetExceeded(KediExecutionError):
    def __init__(
        self, dimension: BudgetDimension, limit: int, consumed: int, scope_depth: int
    ) -> None:
        self.dimension = dimension
        self.limit = limit
        self.consumed = consumed
        self.scope_depth = scope_depth
        super().__init__(
            message=f"Run {dimension} budget exhausted (limit {limit}, consumed {consumed})"
        )


class RunBudgetLedger:
    """One scope in a lineage; all admissions lock the root before charging ancestors."""

    def __init__(self, budget: RunBudget, parent: RunBudgetLedger | None = None) -> None:
        self.budget = budget
        self.parent = parent
        self._spent: dict[BudgetDimension, int] = dict.fromkeys(_LIMITS, 0)
        self._untold = False  # a provider did not say how many tokens a request read
        self._lock = parent._lock if parent is not None else Lock()

    def spent(self, dimension: BudgetDimension) -> int:
        with self._lock:
            return self._spent[dimension]

    def set_budget(self, budget: RunBudget) -> None:
        with self._lock:
            self.budget = self.budget.overlay(budget)

    def has_limit(self, dimension: BudgetDimension) -> bool:
        with self._lock:
            return any(ledger.budget.limit(dimension) is not None for ledger in self._lineage())

    def admit(self, dimension: BudgetDimension) -> None:
        """One more operation. A request is sent while input tokens are left: what it reads is
        known only when it was answered."""
        lineage = self._lineage()
        checked: tuple[BudgetDimension, ...] = (dimension,)
        if dimension == "request":
            checked = ("request", "input_token")
        with self._lock:
            for depth, ledger in enumerate(lineage):
                for name in checked:
                    limit, spent = ledger.budget.limit(name), ledger._spent[name]
                    if limit is None:
                        continue
                    if name == "input_token" and ledger._untold:
                        raise KediExecutionError(
                            "An input_token run budget cannot be kept: the provider did not say how "
                            "many tokens an earlier request read"
                        )
                    if spent >= limit:
                        raise RunBudgetExceeded(name, limit, spent, len(lineage) - depth - 1)
            for ledger in lineage:
                ledger._spent[dimension] += 1

    def charge_input_tokens(self, tokens: int | None) -> None:
        with self._lock:
            for ledger in self._lineage():
                if tokens is None:
                    ledger._untold = True
                else:
                    ledger._spent["input_token"] += tokens

    def _lineage(self) -> list[RunBudgetLedger]:
        """This scope and those around it, the innermost first."""
        lineage: list[RunBudgetLedger] = []
        current: RunBudgetLedger | None = self
        while current is not None:
            lineage.append(current)
            current = current.parent
        return lineage


_ledger: ContextVar[RunBudgetLedger | None] = ContextVar("kedi_run_budget", default=None)


def current_run_budget() -> RunBudgetLedger | None:
    return _ledger.get()


@contextmanager
def run_budget_scope(budget: RunBudget | None) -> Generator[RunBudgetLedger | None, None, None]:
    parent = _ledger.get()
    if budget is None and parent is not None:
        yield parent
        return
    ledger = RunBudgetLedger(budget or RunBudget(), parent)
    token = _ledger.set(ledger)
    try:
        yield ledger
    finally:
        _ledger.reset(token)


def admit_run_operation(dimension: BudgetDimension) -> None:
    from kedi import _durability

    ledger = _ledger.get()
    if ledger is not None:
        ledger.admit(dimension)
    _durability._noted_admission(dimension)


def charge_input_tokens(tokens: int | None) -> None:
    """What a request read, without what the provider had cached (None: it did not say)."""
    ledger = _ledger.get()
    if ledger is not None:
        ledger.charge_input_tokens(tokens)


def has_written_limit(dimension: BudgetDimension) -> bool:
    """Whether a ``> budget:`` in force limits this. It then stands in for Kedi's own default."""
    ledger = _ledger.get()
    return ledger is not None and ledger.has_limit(dimension)


def assert_no_hidden_model_retries(model: object) -> None:
    """SDK retries must be disabled when a strict generation ceiling is requested."""
    ledger = current_run_budget()
    if ledger is None or not ledger.has_limit("request"):
        return
    provider = getattr(model, "provider", None)
    provider_client = getattr(provider, "client", None)
    if provider is not None and not hasattr(provider_client, "max_retries"):
        raise KediExecutionError(
            "A request run budget cannot enforce this provider's opaque retry policy; "
            "use a provider exposing disabled SDK retries"
        )
    clients = (
        model,
        provider_client,
        getattr(model, "root_client", None),
        getattr(model, "root_async_client", None),
    )
    for client in clients:
        if client is not None and hasattr(client, "max_retries"):
            retries = getattr(client, "max_retries")
            if retries != 0:
                raise KediExecutionError(
                    "A request run budget requires provider SDK max_retries=0; "
                    "hidden retries cannot be counted at the model boundary"
                )


def assert_run_budget_supported(adapter: object, *, opaque_tools: bool = False) -> None:
    ledger = _ledger.get()
    if ledger is None:
        return
    from kedi.agent_adapter.meta import declared_capabilities

    capabilities = declared_capabilities(adapter)
    for dimension, name in _LIMITS.items():
        if not ledger.has_limit(dimension):
            continue
        supported = (
            capabilities is not None
            and callable(getattr(capabilities, "supports", None))
            and capabilities.supports(BUDGET_REQUIREMENTS[name])
        )
        if not supported or (dimension == "tool_attempt" and opaque_tools):
            raise KediExecutionError(
                f"Adapter {getattr(adapter, 'shortname', type(adapter).__name__)!r} "
                f"cannot enforce {dimension} run budget for this execution"
            )
