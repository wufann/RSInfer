# Copyright (c) 2026 sgl-project
"""Adapted from mini-sglang/server/api_server.py (9a91cfa, MIT).

See ../LICENSE.mini-sglang. Retains FrontendManager's per-request ack/event maps,
listener, wait_for_ack and StreamingResponse cancellation flow. Changes are the
rsinfer record channel, instance-owned app/lifespan, identity metadata, actual
finish reasons and token counts, and disconnect/stop cleanup.

The frontend is the gate of the engine for changes (doc/specs/empty-apply.md): while one runs it
takes no new requests (503 with ``Retry-After``), and ``Gate`` tells the change how many are open.
"""

from __future__ import annotations

import asyncio
import gc
import json
import secrets
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from core.contracts.columns import Column
from core.contracts.requests import ENDED_BY_CHANGE, AbortRequest, FinishReason, NewRequest, Requests, TokenEvents
from core.contracts.sampling import SamplingParams
from frontend.interfaces import Detokenizer, Message, TextStream, Tokenizer
from frontend.transport import Channel

from .metrics import Metrics

CLOSED = "the engine is being changed; retry shortly"
"""Why a request is turned away while a change empties the engine."""
RETRY_AFTER_S = 1
HINT = ("A change applies to an empty engine. Run the same apply with --wait-empty [SECONDS] to take no new "
        "requests and apply once these ended (3600 s at most by default), or with --force to end them now with "
        "an error and apply.")


class ContentPart(BaseModel):
    type: str
    text: str | None = None


def _arguments_parsed(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
        return call
    try:
        arguments = json.loads(function["arguments"])
    except ValueError:
        return call
    return {**call, "function": {**function, "arguments": arguments}} if isinstance(arguments, dict) else call


class ChatMessage(BaseModel):
    role: str
    """system, user, assistant, tool, or another role the chat template knows."""
    content: str | list[ContentPart] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None
    """These four go to the chat template as given (a template may write tool calls and results, and the
    thinking it keeps); parsing tool calls out of the output is not done here."""

    def extra(self) -> dict[str, Any]:
        out = {k: v for k in ("tool_calls", "tool_call_id", "name", "reasoning_content")
               if (v := getattr(self, k)) is not None}
        if self.tool_calls:  # the wire's JSON string of arguments, the object chat templates take (SGLang's)
            out["tool_calls"] = [_arguments_parsed(c) for c in self.tool_calls]
        return out

    def text(self) -> str:
        """The content as one string: text parts are joined; other parts are refused."""
        if self.content is None or isinstance(self.content, str):
            return self.content or ""
        if any(part.type != "text" or part.text is None for part in self.content):
            raise HTTPException(400, "only text content parts are supported")
        return "".join(part.text or "" for part in self.content)


class StreamOptions(BaseModel):
    include_usage: bool = False
    """The usage comes in a frame of its own, with no choices, before ``[DONE]`` (OpenAI's)."""


class OpenAICompletionRequest(BaseModel):
    model: str
    prompt: str | None = None
    messages: list[ChatMessage] | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    """OpenAI's newer name for ``max_tokens``; it wins when both are given."""
    temperature: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    top_k: int = Field(default=-1, ge=-1, lt=2**31)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    n: int = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    """As SGLang: ``none`` leaves the tools out of the prompt, a named function keeps only it; output is not
    constrained to a call."""
    chat_template_kwargs: dict[str, Any] | None = None
    """Over ``frontend.chat_template_kwargs`` for this request (e.g. ``thinking_mode``)."""
    stop: str | list[str] = Field(default_factory=list)
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    ignore_eos: bool = False
    seed: int | None = Field(default=None, ge=-(2**63), lt=2**63)
    separate_reasoning: bool = True
    """With ``frontend.reasoning_parser``: false leaves the reasoning in ``content`` (SGLang's)."""

    def template_tools(self) -> list[dict[str, Any]] | None:
        """The tools the chat template gets (SGLang's ``serving_chat``)."""
        if not self.tools or self.tool_choice == "none":
            return None
        if isinstance(self.tool_choice, dict):
            name = (self.tool_choice.get("function") or {}).get("name")
            return [t for t in self.tools if (t.get("function") or {}).get("name") == name] or None
        return self.tools


@dataclass
class UserReply:
    uid: int
    incremental_output: str
    finished: bool
    reason: FinishReason | None = None
    error: str | None = None
    error_status: int = 503
    reasoning: str = ""
    """Of the new text, what the reasoning parser took for reasoning (``reasoning_content``)."""


class ReasoningSplit:
    """``frontend.reasoning_parser = "think"``: a chat answer's text before ``</think>`` is reasoning, the
    rest content (SGLang's reasoning parsers). It starts in reasoning when the prompt ends with
    ``<think>`` (the chat template opened it) or the answer starts with it. A piece that may be the
    start of ``<think>`` (at first) or ``</think>`` waits for the next."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, opened: bool) -> None:
        self.reasoning, self.started, self.held = opened, False, ""

    def push(self, text: str, final: bool) -> tuple[str, str]:
        """``(reasoning, content)`` of ``text``, the next piece of the answer."""
        s = self.held + text
        self.held = ""
        if not self.started and s:
            if not final and len(s) < len(self.OPEN) and self.OPEN.startswith(s):
                self.held = s  # may be the answer opening the reasoning itself
                return "", ""
            self.started = True
            if s.startswith(self.OPEN):
                self.reasoning, s = True, s[len(self.OPEN):]
        if not self.reasoning:
            return "", s
        at = s.find(self.CLOSE)
        if at >= 0:
            self.reasoning = False
            return s[:at], s[at + len(self.CLOSE):]
        if not final:
            keep = next((k for k in range(min(len(s), len(self.CLOSE) - 1), 0, -1) if self.CLOSE.startswith(s[-k:])), 0)
            s, self.held = s[:len(s) - keep], s[len(s) - keep:]
        return s, ""


@dataclass
class RequestState:
    decoder: TextStream
    prompt_tokens: int
    identity: str
    completion_tokens: int = 0
    identities: list[str] = field(default_factory=list[str])
    last_epoch: int = -1
    finished: bool = False
    abort_sent: bool = False
    incarnation: int | None = None
    """The scheduler instance it was sent to; ``None`` until it was."""
    last_active: float = field(default_factory=time.monotonic)
    split: ReasoningSplit | None = None
    started: float = field(default_factory=time.monotonic)
    first_token: float | None = None
    steps: int = 0
    """Scheduler steps that gave it tokens: its prefill's, then one per decode (or verify) step."""
    cached: tuple[int, int] = (0, 0)
    """Prompt tokens from the prefix cache: (on the device, from a lower tier); ``TokenEvents.cached``."""


class FrontendManager:
    def __init__(self, model: str, tokenizer: Tokenizer, detokenizer: Detokenizer, channel: Channel,
                 identity: Callable[[], str], *, max_tokens: int = 4096, default_max_tokens: int = 16,
                 max_context_len: int = 0, max_requests: int = 1024, response_timeout_s: float = 120.0,
                 paused: Callable[[], bool] = lambda: False, reasoning_parser: str = "") -> None:
        self.model, self.tokenizer, self.detokenizer, self.channel = model, tokenizer, detokenizer, channel
        self._model_json = json.dumps(model, ensure_ascii=False)
        self.identity, self.max_tokens, self.max_requests = identity, max_tokens, max_requests
        self.default_max_tokens, self.max_context_len = default_max_tokens, max_context_len
        self.metrics = Metrics()
        if reasoning_parser not in ("", "think"):
            raise ValueError(f"frontend.reasoning_parser = {reasoning_parser!r}: '' or 'think'")
        self.think_open = tokenizer.encode(ReasoningSplit.OPEN)[-1] if reasoning_parser else None
        """The token a prompt ends with when the chat template opened the reasoning."""
        self.response_timeout_s = response_timeout_s
        self.uid_counter = secrets.randbits(30) << 32
        self.ack_map: dict[int, list[UserReply]] = {}
        self.event_map: dict[int, asyncio.Event] = {}
        self.states: dict[int, RequestState] = {}
        self.listener: asyncio.Task[None] | None = None
        self.watchdog: asyncio.Task[None] | None = None
        self._now_sec: int = int(time.time())
        self.failure: str | None = None
        """The token stream broke for good (two schedulers writing at once); a reload fixes it."""
        self.incarnation = 0
        self.gate: str | None = None
        """Closed (the change's mode) while a change empties the engine: new requests are turned away."""
        self.paused = paused
        self.built_paused = paused()
        """Built while its process was paused: by a change's Execute, which reloads this unit (or at
        start). The drain closed the instance this one replaces; this one stays closed until the
        process resumes, after the change committed or was undone (Codex, #42)."""
        self.entering = 0
        """Requests between the gate and ``states``: a change that closes the gate waits for them too."""

    def open_requests(self) -> int:
        return len(self.states) + self.entering

    def closed(self) -> bool:
        if self.built_paused and not self.paused():
            self.built_paused = False  # resumed once: later pauses are of changes that keep it
        return self.gate is not None or self.built_paused

    async def start(self) -> None:
        gc.set_threshold(100_000, 50, 50)
        self._now_sec = int(time.time())
        await self.channel.start()
        self.listener = asyncio.create_task(self.listen())
        self.watchdog = asyncio.create_task(self._watchdog())

    async def shutdown(self) -> None:
        for uid in list(self.states):
            with suppress(Exception):
                await self.abort_user(uid, "frontend unloaded")
        for task in (self.watchdog, self.listener):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        await self.channel.close()

    async def _watchdog(self) -> None:
        while True:
            limit = self.response_timeout_s
            await asyncio.sleep(min(0.25, max(0.02, limit * 0.25)))
            now = time.monotonic()
            self._now_sec = int(time.time())
            for uid, state in list(self.states.items()):
                if not state.finished and now - state.last_active >= limit:
                    state.finished = True
                    with suppress(Exception):
                        await self._send_abort(uid, state, "scheduler response timed out")
                    self._ack(UserReply(uid, "", True, error="scheduler response timed out"))

    def _ack(self, reply: UserReply) -> None:
        if reply.uid in self.ack_map:
            self.ack_map[reply.uid].append(reply)
            self.event_map[reply.uid].set()

    def _lost(self, uid: int, state: RequestState) -> None:
        state.finished = True
        self._ack(UserReply(uid, "", True, error="the scheduler was replaced; this request was lost"))

    def _end_replaced(self) -> None:
        """A new scheduler instance knows nothing of the requests sent to an earlier one. Scans
        only when the instance changed; a request not sent yet has no instance and stays."""
        if self.channel.incarnation == self.incarnation:
            return
        self.incarnation = self.channel.incarnation
        for uid, state in self.states.items():
            if not state.finished and state.incarnation is not None and state.incarnation < self.incarnation:
                self._lost(uid, state)

    async def listen(self) -> None:
        try:
            while True:
                epoch, events = await self.channel.receive()
                self._end_replaced()
                await self.deliver(epoch, events)
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.failure = str(exc)
            for uid, state in self.states.items():
                if not state.finished:
                    state.finished = True
                    self._ack(UserReply(uid, "", True, error=self.failure))

    async def deliver(self, epoch: int, events: TokenEvents) -> None:
        ids = [int(x) for x in events.requests.values()]
        offsets = [int(x) for x in events.offsets.values()]
        tokens = [int(x) for x in events.tokens.values()]
        if len(offsets) != len(ids) + 1 or offsets[0] != 0 or offsets[-1] != len(tokens) \
                or any(a > b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("malformed TokenEvents offsets")
        now_mono = time.monotonic()
        self._now_sec = int(time.time())
        if events.load is not None:
            self.metrics.load = events.load
        pieces = {uid: tokens[offsets[i]:offsets[i + 1]] for i, uid in enumerate(ids)}
        for uid in events.finished:
            pieces.setdefault(uid, [])
        for uid in events.errors:
            pieces.setdefault(uid, [])
        for uid, new_tokens in pieces.items():
            state = self.states.get(uid)
            if state is None or state.finished:
                continue
            state.last_active = now_mono
            if uid in events.errors:
                state.finished = True
                # A change forcing the engine empty ended it: the server's doing, retry later (Devin, #42).
                # Known by the error itself: the scheduler may see the change before this frontend (Codex).
                status = 503 if events.errors[uid] == ENDED_BY_CHANGE else 400
                self._ack(UserReply(uid, "", True, error=events.errors[uid], error_status=status))
                continue
            if uid in events.cached:
                state.cached = events.cached[uid]
            if new_tokens:
                state.steps += 1
                if state.first_token is None:
                    state.first_token = now_mono
            state.last_epoch = epoch
            if events.identity not in state.identities:
                state.identities.append(events.identity)
            state.completion_tokens += len(new_tokens)
            reason = events.finished.get(uid)
            piece = state.decoder.push(new_tokens, final=reason is not None)
            if piece.stopped:
                reason = "stop"
                await self._send_abort(uid, state, "stop string matched")
            state.finished = reason is not None
            text, reasoning = piece.text, ""
            if state.split is not None:
                reasoning, text = state.split.push(piece.text, state.finished)
            self._ack(UserReply(uid, text, state.finished, reason, reasoning=reasoning))

    async def submit(self, request: OpenAICompletionRequest, *, chat: bool) -> int:
        self.entering += 1  # before the gate: a change closing it now still sees this request
        try:
            if self.closed():
                raise HTTPException(503, CLOSED, headers={"Retry-After": str(RETRY_AFTER_S)})
            return await self._submit(request, chat=chat)
        finally:
            self.entering -= 1

    async def _submit(self, request: OpenAICompletionRequest, *, chat: bool) -> int:
        if self.failure is not None:
            raise HTTPException(503, self.failure)
        if request.model != self.model:
            raise HTTPException(404, "unknown model")
        if request.n != 1 or request.presence_penalty or request.frequency_penalty:
            raise HTTPException(400, "this frontend supports n=1 and zero repetition penalties")
        limit = self.limit(request)
        if (self.max_tokens and limit > self.max_tokens) or request.top_k < -1:
            raise HTTPException(400, "generation limit or top_k is out of range")
        stops = [request.stop] if isinstance(request.stop, str) else request.stop
        if any(not s for s in stops):
            raise HTTPException(400, "stop strings must not be empty")
        if chat:
            if not request.messages:
                raise HTTPException(400, "messages must not be empty")
            messages = [Message(m.role, m.text(), m.extra()) for m in request.messages]
            tools = request.template_tools()
            prompt = await asyncio.to_thread(self.tokenizer.chat, messages, tools, request.chat_template_kwargs)
        else:
            if request.prompt is None:
                raise HTTPException(400, "prompt is required")
            prompt = await asyncio.to_thread(self.tokenizer.encode, request.prompt)
        if not prompt:
            raise HTTPException(400, "tokenized prompt must not be empty")
        if self.max_context_len and len(prompt) + limit > self.max_context_len:
            raise HTTPException(400, f"{len(prompt)} prompt tokens plus at most {limit} output tokens exceed "
                                     f"the context of {self.max_context_len} tokens")
        if len(self.states) >= self.max_requests:
            raise HTTPException(503, "frontend request capacity reached")
        uid = self.uid_counter
        self.uid_counter += 1
        self.ack_map[uid], self.event_map[uid] = [], asyncio.Event()
        identity = self.identity()
        split = ReasoningSplit(prompt[-1] == self.think_open) \
            if chat and self.think_open is not None and request.separate_reasoning else None
        self.states[uid] = RequestState(self.detokenizer.open(stops), len(prompt), identity, identities=[identity],
                                        split=split)
        new = NewRequest(uid, Column.of("i64", prompt),
                         SamplingParams(request.temperature, request.top_p, request.top_k, request.seed),
                         limit, [] if request.ignore_eos else list(self.tokenizer.stop_token_ids))
        try:
            sent = await self.channel.send(Requests(new=[new]))
        except asyncio.CancelledError:
            self.forget(uid)  # the client went away while it was being sent
            raise
        except Exception as exc:  # noqa: BLE001 - this request alone fails, and says why
            self.forget(uid)
            raise HTTPException(500, f"the request could not be sent: {type(exc).__name__}: {exc}") from exc
        if sent is None:
            self.forget(uid)
            raise HTTPException(503, "no scheduler is reachable right now")
        state = self.states[uid]
        state.incarnation = sent
        self._end_replaced()
        if sent < self.incarnation:  # it went to an instance already known replaced
            self._lost(uid, state)
        return uid

    def limit(self, request: OpenAICompletionRequest) -> int:
        """Output tokens at most: ``max_completion_tokens``, else ``max_tokens``, else the default."""
        for value in (request.max_completion_tokens, request.max_tokens):
            if value is not None:
                return value
        return self.default_max_tokens

    async def wait_for_ack(self, uid: int) -> AsyncGenerator[UserReply]:
        event = self.event_map[uid]
        ack_list = self.ack_map[uid]
        while True:
            if not ack_list:
                await event.wait()
            event.clear()
            pending = ack_list[:]
            ack_list.clear()
            for ack in pending:
                yield ack
                if ack.finished:
                    return

    async def _send_abort(self, uid: int, state: RequestState, reason: str) -> None:
        """Best effort: a scheduler that cannot be reached holds nothing to abort for long, and a
        replaced one never had the request."""
        if not state.abort_sent:
            state.abort_sent = True
            await self.channel.send(Requests(abort=[AbortRequest(uid, reason)]))
            self._end_replaced()

    async def abort_user(self, uid: int, reason: str = "client disconnected") -> bool:
        state = self.states.get(uid)
        if state is None or state.finished:
            return False
        await self._send_abort(uid, state, reason)
        state.finished = True
        self._ack(UserReply(uid, "", True, "abort"))
        return True

    def forget(self, uid: int) -> None:
        state = self.states.pop(uid, None)
        if state is not None and state.incarnation is not None:  # it reached a scheduler
            self.metrics.ended(state.prompt_tokens, state.completion_tokens, state.cached,
                               None if state.first_token is None else state.first_token - state.started,
                               time.monotonic() - state.started, max(state.steps - 1, 0))
        self.ack_map.pop(uid, None)
        self.event_map.pop(uid, None)
        if not self.states:
            gc.collect(0)

    def usage(self, uid: int) -> dict[str, Any]:
        state = self.states[uid]
        return dict(prompt_tokens=state.prompt_tokens, completion_tokens=state.completion_tokens,
                    total_tokens=state.prompt_tokens + state.completion_tokens,
                    prompt_tokens_details={"cached_tokens": sum(state.cached)})

    async def stream_completions(self, uid: int, chat: bool, usage: bool = False) -> AsyncGenerator[bytes]:
        """SSE frames. The usage comes in the last frame with choices, or with ``usage``
        (``stream_options.include_usage``) in a frame of its own, with no choices, before ``[DONE]``."""
        first_chunk = True
        cmpl_prefix = f'data: {{"id": "cmpl-{uid}", "object": "text_completion", "created": '
        chat_prefix = f'data: {{"id": "chatcmpl-{uid}", "object": "chat.completion.chunk", "created": '
        model_mid = f', "model": {self._model_json}, "choices": [{{"index": 0, "finish_reason": null, '
        try:
            async for ack in self.wait_for_ack(uid):
                if ack.error:
                    kind = "invalid_request_error" if ack.error_status < 500 else "server_error"
                    yield self.sse({"error": {"message": ack.error, "type": kind, "code": ack.error_status}})
                    break
                if not ack.finished and not (first_chunk and chat):
                    first_chunk = False
                    now = self._now_sec
                    if not chat:
                        txt = json.dumps(ack.incremental_output, ensure_ascii=False)
                        yield f'{cmpl_prefix}{now}{model_mid}"text": {txt}}}]}}\n\n'.encode()
                    else:
                        parts = {k: v for k, v in (("reasoning_content", ack.reasoning),
                                                   ("content", ack.incremental_output)) if v}
                        dlt = json.dumps(parts, ensure_ascii=False)
                        yield f'{chat_prefix}{now}{model_mid}"delta": {dlt}}}]}}\n\n'.encode()
                    continue
                delta: dict[str, str] = {}
                if first_chunk and chat:
                    delta["role"] = "assistant"
                first_chunk = False
                if ack.reasoning:
                    delta["reasoning_content"] = ack.reasoning
                if ack.incremental_output:
                    delta["content"] = ack.incremental_output
                reason = ack.reason if ack.reason in ("stop", "length") else ("stop" if ack.finished else None)
                choice: dict[str, Any] = {"index": 0, "finish_reason": reason}
                choice.update({"delta": delta} if chat else {"text": ack.incremental_output})
                chunk: dict[str, Any] = {
                    "id": f"{'chatcmpl' if chat else 'cmpl'}-{uid}",
                    "object": "chat.completion.chunk" if chat else "text_completion",
                    "created": self._now_sec, "model": self.model, "choices": [choice],
                }
                if ack.finished:
                    chunk.update(engine_finish_reason=ack.reason, engine_identities=self.states[uid].identities)
                    if not usage:
                        chunk["usage"] = self.usage(uid)
                yield self.sse(chunk)
                if ack.finished and usage:
                    yield self.sse({key: chunk[key] for key in ("id", "object", "created", "model")}
                                   | {"choices": [], "usage": self.usage(uid)})
            yield b"data: [DONE]\n\n"
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self.abort_user(uid)
            finally:
                self.forget(uid)

    @staticmethod
    def sse(value: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(value, ensure_ascii=False)}\n\n".encode()


def create_app(manager: FrontendManager) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        try:
            await manager.start()
            yield
        finally:
            await manager.shutdown()

    app = FastAPI(title="rsinfer", lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
        return JSONResponse({"error": {"message": str(exc.detail), "type": kind}},
                            status_code=exc.status_code, headers=exc.headers)

    @app.get("/health")
    async def health() -> dict[str, str]:
        if manager.failure:
            raise HTTPException(503, manager.failure)
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(manager.metrics.render(manager.model, manager.identity(), manager.open_requests()),
                                 media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": manager.model, "object": "model",
                "created": int(time.time()), "owned_by": "rsinfer"}]}

    @app.delete("/v1/requests/{uid}")
    async def cancel(uid: int) -> dict[str, Any]:
        return {"id": uid, "cancelled": await manager.abort_user(uid, "explicit cancellation")}

    async def completion(req: OpenAICompletionRequest, request: Request, chat: bool) -> Any:
        uid = await manager.submit(req, chat=chat)
        headers = {"x-engine-identity": manager.states[uid].identity, "x-request-id": str(uid)}
        if req.stream:
            usage = req.stream_options is not None and req.stream_options.include_usage
            return StreamingResponse(manager.stream_completions(uid, chat, usage), media_type="text/event-stream",
                                     headers=headers)

        async def collect() -> tuple[str, str, UserReply]:
            chunks: list[str] = []
            thought: list[str] = []
            async for ack in manager.wait_for_ack(uid):
                if ack.error:
                    raise HTTPException(ack.error_status, ack.error, headers={"Retry-After": str(RETRY_AFTER_S)}
                                        if ack.error_status == 503 else None)
                chunks.append(ack.incremental_output)
                thought.append(ack.reasoning)
                if ack.finished:
                    return "".join(chunks), "".join(thought), ack
            raise HTTPException(503, "scheduler ended without a final result")

        task = asyncio.create_task(collect())
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.05)
                if await request.is_disconnected():
                    await manager.abort_user(uid)
                    raise HTTPException(499, "client disconnected")
            content, reasoning, last = task.result()
            reason = last.reason if last.reason in ("stop", "length") else "stop"
            choice: dict[str, Any] = {"index": 0, "finish_reason": reason}
            message: dict[str, Any] = {"role": "assistant", "content": content}
            if manager.states[uid].split is not None:
                message["reasoning_content"] = reasoning or None
            choice.update({"message": message} if chat else {"text": content})
            return JSONResponse({"id": f"{'chatcmpl' if chat else 'cmpl'}-{uid}",
                                 "object": "chat.completion" if chat else "text_completion",
                                 "created": int(time.time()), "model": manager.model, "choices": [choice],
                                 "usage": manager.usage(uid), "engine_finish_reason": last.reason,
                                 "engine_identities": manager.states[uid].identities}, headers=headers)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError, HTTPException):
                await task
            try:
                with anyio.CancelScope(shield=True):
                    await manager.abort_user(uid)
            finally:
                manager.forget(uid)

    @app.post("/v1/chat/completions")
    async def chat(req: OpenAICompletionRequest, request: Request) -> Any:
        return await completion(req, request, True)

    @app.post("/v1/completions")
    async def text(req: OpenAICompletionRequest, request: Request) -> Any:
        return await completion(req, request, False)

    return app


class Gate:
    """``frontend.http``'s ``drain`` action (doc/specs/empty-apply.md). Called by the process host
    at its safe points, while the requests run on the server's thread: it only sets and reads
    plain attributes. In every mode the gate closes until the change committed or was undone;
    ``refuse`` fails the change if a request is open. With ``force`` the scheduler ends them,
    and their responses close here."""

    def __init__(self, manager: FrontendManager) -> None:
        self.manager = manager

    def start_drain(self, args: dict[str, Any]) -> None:
        mode = str(args.get("mode", "refuse"))
        # Closed first, counted after: ``submit`` counts itself before it looks at the gate, so a
        # request either is counted here or finds the gate closed. ``abort()`` opens it again.
        self.manager.gate = mode
        if mode == "refuse" and (n := self.manager.open_requests()):
            raise RuntimeError(f"the frontend has {n} open request(s). {HINT}")

    def drained(self) -> bool:
        return self.manager.gate is None or self.manager.open_requests() == 0

    def drain_deadline(self) -> dict[str, int]:
        raise TimeoutError(f"the frontend still has {self.manager.open_requests()} open request(s); nothing was "
                           "ended for this change, and requests come in again. Retry with a longer --wait-empty, "
                           "or with --force.")

    def commit(self) -> None:
        self.manager.gate = None

    def abort(self) -> None:
        self.manager.gate = None
