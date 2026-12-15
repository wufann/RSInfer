"""Prometheus metrics of the HTTP frontend (``GET /metrics``).

Named as SGLang's, so that AgentX's result tools read them as an SGLang server's (InferenceMINI's
``infx/results/agentic/backends/sglang.py``: token totals, prefix cache hits by tier, KV usage).
A counter's HELP and TYPE name it with ``_total``, as
prometheus_client writes them: the text parser that AIPerf uses takes ``x_total`` for counter ``x`` only then.
Token totals count requests when they end, as SGLang's do; what the scheduler holds (``Load``) comes
with its token events now and then. Those of RSInfer's own are named ``rsinfer:``; the engine's
identity is one of them (a label of its own series: one that changes would restart every counter's
series for the scraper).
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence

from core.contracts.requests import Load

TTFT_BUCKETS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0,
                400.0)
E2E_BUCKETS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0,
               400.0, 800.0, 1600.0, 3600.0)


def _labels(labels: dict[str, str]) -> str:
    def escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")
    return "{" + ",".join(f'{k}="{escape(v)}"' for k, v in labels.items()) + "}"


class Histogram:
    def __init__(self, buckets: Sequence[float]) -> None:
        self.buckets = tuple(buckets)
        self.counts = [0] * len(self.buckets)
        self.sum, self.count = 0.0, 0

    def observe(self, value: float) -> None:
        i = bisect.bisect_left(self.buckets, value)
        if i < len(self.counts):
            self.counts[i] += 1
        self.sum += value
        self.count += 1

    def lines(self, name: str, labels: dict[str, str]) -> list[str]:
        out, total = [], 0
        for bound, n in zip(self.buckets, self.counts, strict=True):
            total += n
            out.append(f"{name}_bucket{_labels(labels | {'le': repr(bound)})} {total}")
        out.append(f"{name}_bucket{_labels(labels | {'le': '+Inf'})} {self.count}")
        out.append(f"{name}_sum{_labels(labels)} {self.sum}")
        out.append(f"{name}_count{_labels(labels)} {self.count}")
        return out


class Metrics:
    def __init__(self) -> None:
        self.prompt_tokens = self.generation_tokens = self.requests = self.decode_steps = 0
        self.cached = {"device": 0, "host": 0}
        self.ttft, self.e2e = Histogram(TTFT_BUCKETS), Histogram(E2E_BUCKETS)
        self.load: Load | None = None
        """The scheduler's, as its last token events said."""

    def ended(self, prompt: int, completion: int, cached: tuple[int, int], ttft: float | None,
              e2e: float, decode_steps: int = 0) -> None:
        """A request that reached the scheduler ended (finished, failed or was cancelled). ``decode_steps``:
        the steps after its first token that gave it tokens (with speculation, its verifications)."""
        self.requests += 1
        self.decode_steps += decode_steps
        self.prompt_tokens += prompt
        self.generation_tokens += completion
        self.cached["device"] += cached[0]
        self.cached["host"] += cached[1]
        if ttft is not None:
            self.ttft.observe(ttft)
        self.e2e.observe(e2e)

    def render(self, model: str, identity: str, open_requests: int) -> str:
        base = {"model_name": model}
        lines: list[str] = []

        def metric(name: str, kind: str, help_: str, samples: list[str]) -> None:
            lines.extend([f"# HELP {name} {help_}", f"# TYPE {name} {kind}", *samples])

        def counter(name: str, help_: str, value: int, labels: dict[str, str] = base) -> None:
            metric(f"{name}_total", "counter", help_, [f"{name}_total{_labels(labels)} {value}"])

        def gauge(name: str, help_: str, values: list[tuple[dict[str, str], float]]) -> None:
            metric(name, "gauge", help_, [f"{name}{_labels(labels)} {value}" for labels, value in values])

        counter("sglang:prompt_tokens", "Prompt tokens of the requests that ended.", self.prompt_tokens)
        counter("sglang:generation_tokens", "Output tokens of the requests that ended.", self.generation_tokens)
        metric("sglang:cached_tokens_total", "counter", "Prompt tokens taken from the prefix cache, by tier.",
               [f"sglang:cached_tokens_total{_labels(base | {'cache_source': source})} {n}"
                for source, n in self.cached.items()])
        counter("sglang:num_requests", "Requests that ended.", self.requests)
        # SGLang's count of verifications: with it, generation tokens less requests less these are the
        # accepted drafts (InferenceMINI's spec_decode reader). Without speculation every one accepts none.
        counter("sglang:spec_verify_calls", "Decode steps that gave a request tokens, summed over the requests "
                "that ended.", self.decode_steps)
        load = self.load
        # With no request open the scheduler holds none, whatever it said last.
        running, waiting = (load.running, load.waiting) if load is not None and open_requests else (0, 0)
        gauge("sglang:num_running_reqs", "Requests with a row.", [(base, running)])
        gauge("sglang:num_queue_reqs", "Requests waiting for a row.", [(base, waiting)])
        usage = load.usage if load is not None else {}
        token_usage = max((used / total for used, total, _ in usage.values() if total), default=0.0)
        gauge("sglang:token_usage", "Fraction of the state items requests hold, of the fullest kind.",
              [(base, token_usage)])
        tokens = sum(total * per for _, total, per in usage.values() if per)
        gauge("sglang:max_total_num_tokens", "Tokens the paged state holds.", [(base, tokens)])
        metric("sglang:time_to_first_token_seconds", "histogram", "Time to the first output token.",
               self.ttft.lines("sglang:time_to_first_token_seconds", base))
        metric("sglang:e2e_request_latency_seconds", "histogram", "Time from request to its end.",
               self.e2e.lines("sglang:e2e_request_latency_seconds", base))
        gauge("rsinfer:state_used", "State items requests hold, per kind; what only the prefix cache holds "
              "counts as free.", [(base | {"kind": kind}, used) for kind, (used, _, _) in usage.items()])
        gauge("rsinfer:state_items", "Usable state items, per kind.",
              [(base | {"kind": kind}, total) for kind, (_, total, _) in usage.items()])
        gauge("rsinfer:engine_info", "The identity the engine serves now.", [(base | {"identity": identity}, 1)])
        return "\n".join(lines) + "\n"
