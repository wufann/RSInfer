# Copyright (c) 2026 sgl-project
"""Adapted from mini-sglang/tokenizer/tokenize.py (9a91cfa, MIT).

See ../LICENSE.mini-sglang. The upstream chat-template -> encode flow is retained;
our wire carries integer columns, so tokenization does not construct torch tensors.

The stop tokens follow SGLang's ``ModelConfig._get_hf_eos_token_id`` (srt/configs/model_config.py;
Apache-2.0, LICENSE.sglang): the ``eos_token_id`` of ``config.json`` and ``generation_config.json``
(each an int or list), unioned with the tokenizer's own EOS token. The config files are read from
``frontend.model_path`` when set, or ``frontend.tokenizer_path`` otherwise.

If the tokenizer has no embedded ``chat_template``, a sibling ``chat_template.jinja`` file is
loaded when present; template keyword arguments are forwarded from
``frontend.chat_template_kwargs`` (a request's ``chat_template_kwargs`` over them, and its ``tools``),
and ``frontend.add_bos`` prepends the tokenizer's BOS token when the tokenizer does not add one
automatically.

A prompt that starts as a recent one did, up to one of that one's special tokens (the next turn of an
agent's conversation: the chat template renders the history again), has only the rest encoded
(``PrefixCache``, ``frontend.tokenize_cache_tokens``): the tokenizer splits text at its added tokens
before anything else, so the ids up to one are the same whatever follows it.
"""

from __future__ import annotations

import importlib
import json
import threading
from array import array
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from frontend.interfaces import Message


def hf_eos_token_ids(path: str) -> set[int]:
    """``_get_hf_eos_token_id``: the ``eos_token_id`` of ``config.json`` and ``generation_config.json``."""
    out: set[int] = set()
    for name in ("config.json", "generation_config.json"):
        file = Path(path, name)
        eos = json.loads(file.read_text()).get("eos_token_id") if file.is_file() else None
        if eos is not None:
            out |= {int(eos)} if isinstance(eos, int) else {int(e) for e in eos}
    return out


class PrefixCache:
    """Token ids of recent prompts, up to their last few special tokens. An entry is keyed by the text up
    to a special token (its length and hash) and holds the ids of that text: a later prompt that starts
    with that text starts with those ids. At most ``tokens`` ids are kept, the least recently used go.
    Called from the frontend's threads: one lock."""

    KEEP = 4
    """Entries a prompt leaves: its last special tokens. The next turn of a conversation shares the
    prompt up to one of the last few (a chat template may render the last turn otherwise)."""
    TRIES = 16
    """Special tokens of a new prompt looked up, from its end."""

    def __init__(self, tokens: int) -> None:
        self.tokens = tokens
        self.held = 0
        """Ids in the arrays the entries share (a prompt's entries share one)."""
        self.entries: OrderedDict[tuple[int, int], tuple[array[int], int]] = OrderedDict()
        """(characters, hash of the text up to them) -> (ids, how many of them)."""
        self.refs: dict[int, int] = {}
        """id() of an array -> the entries that hold it."""
        self.markers: set[str] = set()
        """The special tokens' texts seen at entries' ends: where a new prompt may match one."""
        self.lock = threading.Lock()
        self.hits = self.misses = 0

    def find(self, text: str) -> tuple[int, list[int]] | None:
        """``(characters, ids)`` of the longest cached start of ``text`` among its last special tokens."""
        with self.lock:
            markers = list(self.markers)
        ends: set[int] = set()
        for m in markers:
            at = len(text)
            for _ in range(self.TRIES):
                at = text.rfind(m, 0, at)
                if at < 0:
                    break
                ends.add(at + len(m))
        for end in sorted(ends, reverse=True)[:self.TRIES]:
            key = (end, hash(text[:end]))
            with self.lock:
                hit = self.entries.get(key)
                if hit is not None:
                    self.entries.move_to_end(key)
                    self.hits += 1
                    return end, hit[0][:hit[1]].tolist()
        with self.lock:
            self.misses += 1
        return None

    def keep(self, text: str, ids: list[int], cuts: Sequence[tuple[int, int, int]]) -> None:
        """``ids`` encode ``text``; ``cuts``: ``(token index, start, end)`` of its last special tokens
        (characters), latest first."""
        if not cuts or self.tokens <= 0:
            return
        n = cuts[0][0] + 1
        if n > self.tokens:
            return
        stored = array("i", ids[:n])
        keyed = [((end, hash(text[:end])), j, text[start:end]) for j, start, end in cuts[:self.KEEP]]
        with self.lock:
            self.refs[id(stored)] = 0
            self.held += n
            for key, j, marker in keyed:
                self.markers.add(marker)
                old = self.entries.pop(key, None)
                if old is not None:
                    self._drop(old[0])
                self.entries[key] = (stored, j + 1)
                self.refs[id(stored)] += 1
            while self.held > self.tokens and self.entries:
                self._drop(self.entries.popitem(last=False)[1][0])

    def _drop(self, stored: array[int]) -> None:
        self.refs[id(stored)] -= 1
        if not self.refs[id(stored)]:
            del self.refs[id(stored)]
            self.held -= len(stored)


class HFTokenizer:
    def __init__(self, path: str, model_path: str = "", add_bos: bool = False,
                 template_kwargs: Mapping[str, Any] | None = None, cache_tokens: int = 0) -> None:
        if not path:
            raise ValueError("frontend.tokenizer_path must name a local tokenizer directory")
        module = importlib.import_module("transformers")
        self.tokenizer: Any = module.AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("the frontend requires a fast tokenizer for incremental decoding")
        self._backend: Any = self.tokenizer.backend_tokenizer
        template = Path(path, "chat_template.jinja")
        if not getattr(self.tokenizer, "chat_template", None) and template.is_file():
            self.tokenizer.chat_template = template.read_text()
        eos = self.tokenizer.eos_token_id
        self._stop = sorted(hf_eos_token_ids(model_path or path) | ({int(eos)} if eos is not None else set()))
        bos = self.tokenizer.bos_token_id
        if add_bos and bos is None:
            raise ValueError("frontend.add_bos: the tokenizer has no BOS token")
        self.bos = int(bos) if add_bos else None
        """The token a prompt starts with, when the tokenizer does not put it there itself."""
        self.template_kwargs = dict(template_kwargs or {})
        self.added = {int(i): str(t.content) for i, t in self.tokenizer.added_tokens_decoder.items()
                      if not (t.lstrip or t.rstrip or t.single_word)}
        """The added tokens' ids and texts: the tokenizer splits a text at them first (those that take no
        space around them along, or match whole words only)."""
        a = self._backend.encode("a", add_special_tokens=True).ids
        plain = self._backend.encode("a", add_special_tokens=False).ids
        # A post-processor that appends tokens would make a cached start differ from a whole encode.
        prefix_only = bool(plain) and list(a[len(a) - len(plain):]) == list(plain)
        self.cache = PrefixCache(cache_tokens) if cache_tokens > 0 and self.added and prefix_only else None

    @property
    def stop_token_ids(self) -> Sequence[int]:
        return self._stop

    def encode(self, text: str) -> list[int]:
        ids = self._encode(text)
        if self.bos is not None and ids[:1] != [self.bos]:
            ids.insert(0, self.bos)
        return ids

    def _encode(self, text: str) -> list[int]:
        cache = self.cache
        if cache is None:
            return list(self._backend.encode(text, add_special_tokens=True).ids)
        hit = cache.find(text)
        base, head = hit if hit is not None else (0, [])
        enc = self._backend.encode(text[base:], add_special_tokens=hit is None)
        tail: list[int] = enc.ids
        ids = head + tail
        cuts: list[tuple[int, int, int]] = []
        for j in range(len(tail) - 1, -1, -1):
            content = self.added.get(tail[j])
            span = enc.token_to_chars(j) if content is not None else None
            if span is None or span[1] <= span[0]:
                continue  # not an added token, or one the post-processor put there
            start, end = base + span[0], base + span[1]
            if text[start:end] != content:  # offsets not in characters: no cache
                self.cache = None
                return ids
            cuts.append((len(head) + j, start, end))
            if len(cuts) == PrefixCache.KEEP:
                break
        cache.keep(text, ids, cuts)
        return ids

    def chat(self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]] | None = None,
             template_kwargs: Mapping[str, Any] | None = None) -> list[int]:
        kwargs = {**self.template_kwargs, **(template_kwargs or {})}
        if tools:
            kwargs["tools"] = list(tools)
        prompt = self.tokenizer.apply_chat_template(
            [{**m.extra, "role": m.role, "content": m.content} for m in messages],
            tokenize=False, add_generation_prompt=True, **kwargs)
        return self.encode(str(prompt))

    def decode(self, tokens: Sequence[int]) -> str:
        if not tokens:
            return ""
        ids = tokens if isinstance(tokens, list) else list(tokens)
        return str(self._backend.decode(ids, skip_special_tokens=True))


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("frontend.tokenizer@1", HFTokenizer(config["frontend.tokenizer_path"],
                                                        config["frontend.model_path"], config["frontend.add_bos"],
                                                        dict(config["frontend.chat_template_kwargs"]),
                                                        config["frontend.tokenize_cache_tokens"]))
