"""Local interfaces between the frontend units; independent of GPU execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import msgspec


class Message(msgspec.Struct, frozen=True):
    role: str
    content: str
    extra: dict[str, Any] = {}
    """The message's other fields for the chat template, as the request gave them (``tool_calls``,
    ``tool_call_id``, ``name``, ``reasoning_content``)."""


class Tokenizer(Protocol):
    @property
    def stop_token_ids(self) -> Sequence[int]: ...
    def encode(self, text: str) -> list[int]: ...
    def chat(self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]] | None = None,
             template_kwargs: Mapping[str, Any] | None = None) -> list[int]:
        """The prompt of ``messages``: ``tools`` and ``template_kwargs`` (over the configured ones) go to
        the chat template."""
        ...
    def decode(self, tokens: Sequence[int]) -> str: ...


class TextPiece(msgspec.Struct, frozen=True):
    text: str
    stopped: bool = False


class TextStream(Protocol):
    def push(self, tokens: Sequence[int], *, final: bool = False) -> TextPiece: ...


class Detokenizer(Protocol):
    def open(self, stops: Sequence[str] = ()) -> TextStream: ...
