"""The OpenAI-compatible router: ``POST /v1/chat/completions`` plus ``/v1/models``,
``/healthz`` and ``/stats``.

The router only ever serves the benchmarked task prompts (ADR 5): the client calls model
``local-enough/<task>`` with the raw input as the last user message, and the server renders the same prompt
template ``bench`` used, calls the plan's fallback chain with :mod:`local_enough.route.gates` (the same gate
code ``route.simulate`` uses), and returns the canonical parsed answer. Request and response bodies are never
logged; the module logger records only task, model, status and latency.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from local_enough.bench.ledger import BudgetExceeded, Ledger, reservation_usd, settled_cost, usage_meta
from local_enough.config import RouteConfig
from local_enough.providers.openai_compat import ChatClient, Endpoint
from local_enough.route import gates as gates_module
from local_enough.route.planner import STATUS_UNSERVABLE, Plan, TaskPlan
from local_enough.stats import p50_p95
from local_enough.tasks import registry
from local_enough.tasks.base import Item, Parsed, TaskSpec

logger = logging.getLogger("local_enough.route.server")

MODEL_PREFIX = "local-enough/"

# Compatibility for callers constructing an app without a price table. A CLI run always
# supplies the snapshot (possibly empty); never fill in a missing entry in that table.
_FALLBACK_PRICE = {"prompt": 2e-5, "completion": 2e-5}


def _task_from_model(model: str) -> str:
    return model[len(MODEL_PREFIX) :] if model.startswith(MODEL_PREFIX) else model


def _openai_error(message: str, error_type: str, code: str | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"message": message, "type": error_type}
    if code is not None:
        error["code"] = code
    return {"error": error}


MAX_REQUEST_BYTES = 1_048_576
LATENCY_WINDOW = 4096


async def _read_chat(request: Request) -> dict[str, Any] | JSONResponse:
    """Bound even chunked requests. Error bodies must not echo the input."""
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        return JSONResponse(_openai_error("expected application/json", "invalid_request_error"), status_code=415)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_REQUEST_BYTES:
            return JSONResponse(_openai_error("body exceeds 1 MiB", "invalid_request_error"), status_code=413)
        raw.extend(chunk)
    try:
        body = json.loads(raw.decode("utf-8"))
        if isinstance(body, dict) and isinstance(body.get("model"), str) and body["model"].strip():
            return body
    except (ValueError, RecursionError):
        pass
    return JSONResponse(
        _openai_error("expected a JSON object with a model name", "invalid_request_error"), status_code=400
    )


def _last_user_message(messages: object) -> str:
    if isinstance(messages, list) and all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages):
        for message in reversed(messages):
            if message["role"] == "user":
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    content.encode("utf-8")
                    return content
                break
    raise ValueError("expected a non-empty user message")


@dataclass
class _TaskStats:
    count: int = 0
    escalations: int = 0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=LATENCY_WINDOW))
    calls_by_class: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def to_dict(self) -> dict[str, Any]:
        p50, p95 = p50_p95(list(self.latencies_ms))
        return {
            "count": self.count,
            "escalations": self.escalations,
            "p50_ms": p50,
            "p95_ms": p95,
            "calls_by_class": dict(self.calls_by_class),
        }


class _RouterStats:
    """In-process counters for ``/stats``. Never holds request/response text."""

    def __init__(self) -> None:
        self.tasks: dict[str, _TaskStats] = defaultdict(_TaskStats)
        self.spend_usd = 0.0

    def record(self, task: str, *, escalated: bool, latency_ms: float, calls_by_class: dict[str, int]) -> None:
        stat = self.tasks[task]
        stat.count += 1
        if escalated:
            stat.escalations += 1
        stat.latencies_ms.append(latency_ms)
        for cls, n in calls_by_class.items():
            stat.calls_by_class[cls] += n

    def to_dict(self) -> dict[str, Any]:
        return {"spend_usd": self.spend_usd, "tasks": {name: s.to_dict() for name, s in self.tasks.items()}}


@dataclass
class _Attempt:
    raw: str
    ok: bool
    latency_ms: float
    usage: dict[str, int]


@dataclass
class _ChainOutcome:
    served_model_id: str | None
    parsed: Parsed | None
    gate_label: str
    escalated: bool
    latency_ms: float
    usage: dict[str, int]
    calls_by_class: dict[str, int]


def _baseline_answer(gate_ctx: gates_module.GateContext, spec: TaskSpec, user_input: str) -> str | None:
    if spec.kind == "classification":
        tfidf = gate_ctx.tfidf.get(spec.name)
        return tfidf.respond(user_input) if tfidf else None
    if spec.kind == "pii_redaction":
        return gate_ctx.regex_pii.respond(user_input)
    if spec.kind == "entity_matching":
        fuzzy = gate_ctx.fuzzy.get(spec.name)
        return fuzzy.respond(user_input) if fuzzy else None
    return None


_EMPTY_USAGE: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


async def _attempt_cloud(
    model_id: str,
    task: str,
    endpoint: Endpoint,
    messages: list[dict[str, str]],
    max_tokens: int,
    client: ChatClient,
    ledger: Ledger,
    price: dict[str, Any],
) -> _Attempt | None:
    """One cloud call, reserved and settled in the ledger; ``None`` if the budget cap would be exceeded."""
    try:
        reserve_usd = reservation_usd(messages, max_tokens, endpoint.reasoning_allowance_tokens, price)
    except (ValueError, OverflowError):
        logger.warning("skipping %s: invalid price snapshot or token limit", model_id)
        return None
    try:
        meta = {"model_id": model_id, "command": "route", "task": task}
        async with ledger.reserve(reserve_usd, meta) as reservation:
            t0 = time.perf_counter()
            result = await client.complete(endpoint, messages, max_tokens, temperature=0.0)
            latency_ms = (time.perf_counter() - t0) * 1000
            actual, source = settled_cost(result, price, estimate=reserve_usd)
            reservation.settle(actual, source, usage_meta(result))
    except BudgetExceeded:
        return None
    usage = {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.prompt_tokens + result.completion_tokens,
    }
    return _Attempt(raw=result.text, ok=result.error is None, latency_ms=latency_ms, usage=usage)


async def _attempt_local(
    endpoint: Endpoint, messages: list[dict[str, str]], max_tokens: int, client: ChatClient
) -> _Attempt:
    t0 = time.perf_counter()
    result = await client.complete(endpoint, messages, max_tokens, temperature=0.0)
    latency_ms = (time.perf_counter() - t0) * 1000
    usage = {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.prompt_tokens + result.completion_tokens,
    }
    return _Attempt(raw=result.text, ok=result.error is None, latency_ms=latency_ms, usage=usage)


def _attempt_baseline(gate_ctx: gates_module.GateContext, spec: TaskSpec, user_input: str) -> _Attempt:
    t0 = time.perf_counter()
    raw = _baseline_answer(gate_ctx, spec, user_input)
    latency_ms = (time.perf_counter() - t0) * 1000
    return _Attempt(raw=raw or "", ok=raw is not None, latency_ms=latency_ms, usage=dict(_EMPTY_USAGE))


async def _call_chain(
    *,
    tp: TaskPlan,
    spec: TaskSpec,
    item: Item,
    endpoints: dict[str, Endpoint],
    gate_ctx: gates_module.GateContext,
    ledger: Ledger,
    client: ChatClient,
    prices: dict[str, dict[str, Any]],
) -> _ChainOutcome:
    module = registry.get_kind(spec.kind)
    messages = module.render_messages(spec, item)
    user_input = module.user_input(spec, item)
    max_tokens = spec.output_cap()

    total_latency_ms = 0.0
    escalated = False
    usage = dict(_EMPTY_USAGE)
    calls_by_class: dict[str, int] = defaultdict(int)
    served_model_id: str | None = None
    served_parsed: Parsed | None = None
    gate_label = "n/a"
    fallback_parsed: Parsed | None = None

    for model_id in tp.chain_model_ids():
        kind = tp.candidate_kind(model_id)
        if kind not in ("baseline", "local", "cloud") or (tp.local_only and kind == "cloud"):
            escalated = True
            continue

        if kind == "baseline":
            attempt: _Attempt | None = _attempt_baseline(gate_ctx, spec, user_input)
        else:
            endpoint = endpoints.get(model_id)
            # The serving config can differ from the run used to build the plan.
            if endpoint is None or endpoint.kind != kind or endpoint.model_id != model_id:
                escalated = True
                continue
            if kind == "cloud":
                price = prices.get(model_id, {})
                attempt = await _attempt_cloud(
                    model_id, spec.name, endpoint, messages, max_tokens, client, ledger, price
                )
            else:
                attempt = await _attempt_local(endpoint, messages, max_tokens, client)

        if attempt is None:  # reservation refused; no upstream call was made
            escalated = True
            continue

        calls_by_class[kind] += 1
        total_latency_ms += attempt.latency_ms
        for key in usage:
            usage[key] += attempt.usage[key]
        if not attempt.ok:
            escalated = True
            continue

        parsed = module.parse(spec, attempt.raw)
        if not parsed.ok:
            escalated = True
            continue
        if model_id == tp.best_quality_model_id:
            fallback_parsed = parsed

        gr = gates_module.gate(spec, item, parsed, gate_ctx, format_only=kind == "baseline")
        if gr.passed:
            served_model_id = model_id
            gate_label = "format-only" if kind == "baseline" else "passed"
            served_parsed = parsed
            break
        escalated = True

    # This "serve the best-quality answer anyway" fallback is only for a task that isn't
    # local-only. A local-only task whose chain is exhausted (every candidate errored or failed the gate,
    # including a gate failure on the last fallback) must 503 instead -- never serve a degraded answer.
    if served_model_id is None and fallback_parsed is not None and not tp.local_only:
        served_model_id = tp.best_quality_model_id
        served_parsed = fallback_parsed
        gate_label = "failed"

    return _ChainOutcome(
        served_model_id, served_parsed, gate_label, escalated, total_latency_ms, usage, dict(calls_by_class)
    )


def create_app(
    plan: Plan,
    specs: dict[str, TaskSpec],
    endpoints: dict[str, Endpoint],
    gate_ctx: gates_module.GateContext,
    ledger: Ledger,
    route_cfg: RouteConfig | None,
    prices: dict[str, dict[str, Any]] | None = None,
) -> FastAPI:
    """Build the FastAPI router app. ``endpoints`` covers every local/cloud model in the plan's chains;
    baseline candidates are served in-process from ``gate_ctx``'s own baseline objects. ``prices`` maps cloud
    model ids to their price-snapshot entry and sizes ledger reservations exactly as in ``bench``."""
    client = ChatClient()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with client:
            yield

    app = FastAPI(title="local-enough router", docs_url=None, redoc_url=None, lifespan=lifespan)
    stats = _RouterStats()
    stats.spend_usd = ledger.total_spent()
    price_table = prices if prices is not None else dict.fromkeys(endpoints, _FALLBACK_PRICE)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        body = await _read_chat(request)
        if isinstance(body, JSONResponse):
            return body
        if body.get("stream"):
            return JSONResponse(
                status_code=400,
                content=_openai_error(
                    "streaming responses are not supported", "invalid_request_error", "stream_unsupported"
                ),
            )
        task_name = _task_from_model(str(body.get("model") or ""))
        tp = plan.tasks.get(task_name)
        spec = specs.get(task_name)
        if tp is None or spec is None:
            return JSONResponse(
                status_code=404,
                content=_openai_error(f"unknown task {task_name!r}", "invalid_request_error", "unknown_task"),
            )

        if task_name in plan.local_only_tasks or (route_cfg is not None and route_cfg.is_local_only(task_name)):
            tp = replace(tp, local_only=True)

        if tp.status == STATUS_UNSERVABLE:
            logger.info("task=%s model=- status=503 latency_ms=0", task_name)
            return JSONResponse(
                status_code=503,
                content=_openai_error(
                    f"task {task_name!r} has no candidate meeting the quality bar",
                    "server_error",
                    "local_only_below_bar",
                ),
            )

        module = registry.get_kind(spec.kind)
        try:
            raw_input = _last_user_message(body.get("messages"))
            item = module.item_from_input(spec, raw_input)
        except (ValueError, KeyError, TypeError, RecursionError):
            return JSONResponse(
                _openai_error("invalid user message for this task", "invalid_request_error", "invalid_messages"),
                status_code=400,
            )

        outcome = await _call_chain(
            tp=tp,
            spec=spec,
            item=item,
            endpoints=endpoints,
            gate_ctx=gate_ctx,
            ledger=ledger,
            client=client,
            prices=price_table,
        )
        stats.record(
            task_name, escalated=outcome.escalated, latency_ms=outcome.latency_ms, calls_by_class=outcome.calls_by_class
        )
        stats.spend_usd = ledger.total_spent()

        if outcome.served_model_id is None or outcome.parsed is None:
            logger.info("task=%s model=- status=503 latency_ms=%.1f", task_name, outcome.latency_ms)
            code = "local_only_unavailable" if tp.local_only else "upstream_unavailable"
            return JSONResponse(
                status_code=503,
                content=_openai_error(f"no candidate for task {task_name!r} produced an answer", "server_error", code),
            )

        display_model = _display_model(outcome.served_model_id, tp, endpoints)
        logger.info("task=%s model=%s status=200 latency_ms=%.1f", task_name, display_model, outcome.latency_ms)
        response_body = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": display_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": outcome.parsed.content},
                    "finish_reason": "stop",
                }
            ],
            "usage": outcome.usage,
        }
        return JSONResponse(
            content=response_body,
            headers={
                "x-local-enough-model": display_model,
                "x-local-enough-escalated": "true" if outcome.escalated else "false",
                "x-local-enough-gate": outcome.gate_label,
                "x-local-enough-upstream-ms": f"{outcome.latency_ms:.1f}",
            },
        )

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": f"{MODEL_PREFIX}{name}", "object": "model", "owned_by": "local-enough"}
                for name in sorted(plan.tasks)
            ],
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    async def get_stats() -> dict[str, Any]:
        return stats.to_dict()

    return app


def _display_model(model_id: str, tp: TaskPlan, endpoints: dict[str, Endpoint]) -> str:
    kind = tp.candidate_kind(model_id)
    if kind == "baseline":
        return model_id
    endpoint = endpoints.get(model_id)
    return endpoint.display_model if endpoint is not None else model_id
