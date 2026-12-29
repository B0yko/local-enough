"""A per-process reservation cap for estimated cloud costs.

Reject calls whose estimate would put settled plus outstanding spend over budget. Actual invoices
can exceed estimates, and independent processes do not share their in-flight reservations.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import math
import os
import warnings
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from local_enough.paths import ledger_path
from local_enough.providers.openai_compat import ChatResult, Message

_ENV_BUDGET_VAR = "LOCAL_ENOUGH_BUDGET_USD"


class BudgetExceeded(RuntimeError):
    """Raised before a call is sent if it would push spend past the cap."""

    def __init__(self, cap_usd: float, would_be_usd: float) -> None:
        super().__init__(f"reserving this call would reach ${would_be_usd:.4f}, over the ${cap_usd:.4f} cap")
        self.cap_usd = cap_usd
        self.would_be_usd = would_be_usd


def estimate_tokens(messages: Sequence[Message]) -> int:
    """A conservative token estimate: ``sum(ceil(len(content) / 3.0) + 8)`` over the messages."""
    return sum(math.ceil(len(m.get("content", "")) / 3.0) + 8 for m in messages)


def reservation_usd(
    messages: Sequence[Message], max_tokens: int, reasoning_allowance: int, price: dict[str, Any]
) -> float:
    """``(prompt_estimate × input_price + (max_tokens + reasoning_allowance) × output_price) × 1.2``."""
    if not isinstance(price, dict) or max_tokens < 1 or reasoning_allowance < 0:
        raise ValueError("invalid price or token limit")
    input_price = _amount(price.get("prompt"))
    output_price = _amount(price.get("completion"))
    estimate = (estimate_tokens(messages) * input_price + (max_tokens + reasoning_allowance) * output_price) * 1.2
    return _amount(estimate)


def settled_cost(result: ChatResult, price: dict[str, Any], *, estimate: float | None = None) -> tuple[float, str]:
    """``usage.cost`` when the provider reports it, else tokens × snapshot price.

    ``completion_tokens`` already includes reasoning tokens (OpenAI usage convention), so they are not added twice.
    """
    if result.error == "invalid_response" and estimate is not None:
        return estimate, "reservation (invalid response)"
    if result.cost_usd is not None:
        return result.cost_usd, "usage.cost"
    if result.error is None and not (result.prompt_tokens or result.completion_tokens) and estimate is not None:
        return estimate, "reservation (missing usage)"
    input_price = _amount(price.get("prompt"))
    output_price = _amount(price.get("completion"))
    return result.prompt_tokens * input_price + result.completion_tokens * output_price, "tokens x snapshot"


def usage_meta(result: ChatResult) -> dict[str, Any]:
    """Token counts and upstream provider for a ledger line; never request or response text."""
    return {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "reasoning_tokens": result.reasoning_tokens,
        "cached_tokens": result.cached_tokens,
        "provider": result.provider,
    }


def _amount(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a non-negative, finite USD amount")
    try:
        if math.isfinite(value) and value >= 0:
            return float(value)
    except OverflowError:
        pass
    raise ValueError("expected a non-negative, finite USD amount")


def _read_settled_total(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0.0
    with path.open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                total = _amount(total + _amount(record["actual_usd"]))
            except (ValueError, KeyError, TypeError, RecursionError):
                raise ValueError(
                    f"{path}:{number}: invalid cost ledger entry; verify spend before continuing"
                ) from None
    return total


@dataclass
class Reservation:
    """A held budget slot; call ``settle`` once the call finishes, with any actual cost."""

    estimate_usd: float
    meta: dict[str, Any]
    _ledger: Ledger
    _settled: bool = field(default=False, repr=False)

    def settle(self, actual_usd: float, cost_source: str, usage_meta: dict[str, Any] | None = None) -> None:
        """Record the actual cost and release the reservation. Safe to call at most once."""
        if self._settled:
            raise RuntimeError("Reservation.settle() called more than once")
        actual_usd = _amount(actual_usd)
        self._settled = True
        self._ledger._settle(self, actual_usd, cost_source, usage_meta or {})


class Ledger:
    """Append-only JSONL cost ledger, capped at ``min(cap_usd, $LOCAL_ENOUGH_BUDGET_USD)``."""

    def __init__(
        self,
        project: str,
        cap_usd: float,
        warn_usd: float | None,
        run_dir: Path | None = None,
    ) -> None:
        self.project = project
        env_cap = os.environ.get(_ENV_BUDGET_VAR)
        self.cap_usd = min(_amount(cap_usd), _amount(float(env_cap))) if env_cap else _amount(cap_usd)
        self.warn_usd = warn_usd
        self.run_dir = run_dir

        self.path = ledger_path(project)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)

        self._lock = asyncio.Lock()
        self._committed_usd = _read_settled_total(self.path)
        self._outstanding_usd = 0.0
        self._warned = self.warn_usd is not None and self._committed_usd >= self.warn_usd

    def total_spent(self) -> float:
        return self._committed_usd

    @property
    def outstanding_usd(self) -> float:
        """Sum of reservations not yet settled. Exposed mainly so tests can assert the cap holds."""
        return self._outstanding_usd

    @asynccontextmanager
    async def reserve(self, estimate_usd: float, meta: dict[str, Any]) -> AsyncIterator[Reservation]:
        """Reserve budget for one call. Raises :class:`BudgetExceeded` before the call is sent."""
        estimate_usd = _amount(estimate_usd)
        async with self._lock:
            would_be = self._committed_usd + self._outstanding_usd + estimate_usd
            if would_be > self.cap_usd:
                raise BudgetExceeded(self.cap_usd, would_be)
            self._outstanding_usd += estimate_usd

        reservation = Reservation(estimate_usd=estimate_usd, meta=dict(meta), _ledger=self)
        try:
            yield reservation
        finally:
            if not reservation._settled:
                async with self._lock:
                    self._outstanding_usd -= estimate_usd
                warnings.warn(
                    f"ledger reservation for {meta.get('model_id', '?')!r} was never settled; releasing it",
                    stacklevel=2,
                )

    def _settle(
        self, reservation: Reservation, actual_usd: float, cost_source: str, usage_meta: dict[str, Any]
    ) -> None:
        # Synchronous and awaits nothing: under asyncio's cooperative scheduling this whole method
        # runs without yielding control, so it needs no lock to stay race-free against other tasks.
        self._outstanding_usd -= reservation.estimate_usd
        self._committed_usd += actual_usd
        crossed_warn = self.warn_usd is not None and not self._warned and self._committed_usd >= self.warn_usd
        if crossed_warn:
            self._warned = True
        record = {
            **reservation.meta,
            **usage_meta,
            "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reserved_usd": reservation.estimate_usd,
            "actual_usd": actual_usd,
            "cost_source": cost_source,
        }
        self._write_line(record)
        if crossed_warn:
            warnings.warn(
                f"ledger for {self.project!r} crossed the ${self.warn_usd:.2f} warning level "
                f"(now ${self._committed_usd:.4f})",
                stacklevel=2,
            )

    def _write_line(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True) + "\n"
        for target in (self.path, self.run_dir / "cost_ledger.jsonl" if self.run_dir else None):
            if target is None:
                continue
            with target.open("a", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    fh.write(line)
                    fh.flush()
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
