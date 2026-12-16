"""``GraphPlan`` records a graph per variant its varied backends name (``varied_backends``) and replays the one
the step's ``prepare`` chose."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, cast

import torch

from core.plan.graph import GraphPlan, padding_row


class _Graph:
    def replay(self) -> None:
        pass

    def close(self) -> None:
        pass


class _Recorder:
    @contextmanager
    def warmup(self) -> Generator[None]:
        yield

    @contextmanager
    def capture(self) -> Generator[_Graph]:
        yield _Graph()


class _Varied:
    """Two variants; the step's is ``choice`` unless one is being recorded."""

    def __init__(self) -> None:
        self.choice = False
        self.recording: bool | None = None
        self.variant = True

    def prepare(self, batch: Any, plan: Any, key: Any) -> None:
        self.variant = self.recording if self.recording is not None else self.choice

    def graph_variants(self, size: int) -> tuple[bool, ...]:
        return (True, False)

    def graph_variant(self) -> bool:
        return self.variant

    def record_graph_variant(self, key: bool | None) -> None:
        self.recording = key


class _Model:
    def __init__(self, backend: _Varied) -> None:
        self.backend = backend

    def forward(self, inputs: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
        return torch.full((inputs.shape[0], 2), 1.0 if self.backend.variant else 2.0)


def test_a_graph_per_variant_and_the_step_replays_its_own() -> None:
    backend = _Varied()
    plan = GraphPlan(1, torch.device("cpu"), [cast(Any, backend)])
    plan.capture(None, _Model(backend), [], _Recorder())  # pyright: ignore[reportArgumentType]
    assert set(plan.graphs) == {(True,), (False,)}
    assert backend.recording is None, "recording a variant ends with the backend choosing again"
    ids, positions, last = torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64), torch.zeros(1)
    for choice, value in ((False, 2.0), (True, 1.0)):
        backend.choice = choice
        out = plan.run(None, padding_row(), ids, positions, last)  # pyright: ignore[reportArgumentType]
        assert out.tolist() == [[value, value]]
    plan.close()
    assert plan.graphs == {}


def test_backends_without_variants_record_one_graph() -> None:
    backend = _Varied()
    plan = GraphPlan(1, torch.device("cpu"), [])
    plan.capture(None, _Model(backend), [], _Recorder())  # pyright: ignore[reportArgumentType]
    assert list(plan.graphs) == [()]
