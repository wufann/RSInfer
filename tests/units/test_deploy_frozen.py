"""``deploy/rsinfer.py``: a run directory with a ``frozen`` file takes no change (an evaluation of the engine
as it is runs); a dry run and everything else still go."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest


def test_a_frozen_engine_refuses_apply_and_sleep_but_not_a_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    import core.control.client
    from deploy import rsinfer

    calls: list[list[str]] = []
    monkeypatch.setattr(core.control.client, "main", lambda argv: calls.append(argv) or 0)
    args = argparse.Namespace(run=tmp_path, control="tcp://127.0.0.1:1", rest=["apply", "--source", "."])
    assert rsinfer.frozen(tmp_path) == ""
    (tmp_path / "frozen").write_text("agentx eval dev-1\n")
    assert rsinfer.cmd_control(args) == 2 and calls == []
    assert "frozen: agentx eval dev-1" in capsys.readouterr().err
    assert rsinfer.cmd_sleep(argparse.Namespace(run=tmp_path, control="tcp://127.0.0.1:1"), True) == 2 and calls == []
    args.rest = ["apply", "--source", ".", "--dry-run"]
    assert rsinfer.cmd_control(args) == 0 and len(calls) == 1
    args.rest = ["status"]
    assert rsinfer.cmd_control(args) == 0 and len(calls) == 2
    (tmp_path / "frozen").unlink()
    args.rest = ["apply", "--source", "."]
    assert rsinfer.cmd_control(args) == 0 and len(calls) == 3
