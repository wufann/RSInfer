"""The ``rocm`` package device: an AMD GPU under a ROCm build of torch (which names it ``cuda``) is probed
as device ``rocm`` with its ``gfx`` arch, matches only packages that list ``rocm``, and is never a
near match for an NVIDIA (``sm``) package or the reverse."""

from __future__ import annotations

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from deploy.pkg import cli
from deploy.pkg.env import (
    TargetProfile,
    _arch_distance,  # pyright: ignore[reportPrivateUsage]
    check_compat,
    merge_profile,
    package_device,
    probe_environment,
    profile_matches_local_host,
    torch_gpu,
)
from deploy.pkg.manifest import PackageManifest, load_package

_n = count()


def fake_gpu(monkeypatch: pytest.MonkeyPatch, *, hip: str | None, arch: str = "gfx950:sramecc+:xnack-",
             capability: tuple[int, int] = (10, 0), cuda: str | None = "13.0") -> None:
    """This process's torch as a build with one GPU: ROCm (``hip`` set) or CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: capability)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i=0: SimpleNamespace(gcnArchName=arch))
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", None if hip else cuda)


def manifest(tmp: Path, devices: list[str], archs: list[str] | None = None) -> PackageManifest:
    """A kernel package's manifest with these ``devices`` and ``archs``."""
    root = tmp / f"pkg{next(_n)}"
    root.mkdir()
    (root / "package.toml").write_text("\n".join([
        "[package]", 'name = "kernels-x"', 'version = "0.1.0"', 'category = "kernel"', 'description = "x"',
        "[compat]", "devices = [" + ", ".join(f'"{d}"' for d in devices) + "]",
        "archs = [" + ", ".join(f'"{a}"' for a in archs or []) + "]",
    ]) + "\n")
    return load_package(root)


def test_a_rocm_build_is_probed_as_rocm_with_its_gfx_arch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_gpu(monkeypatch, hip="7.0.51831", capability=(9, 5))
    assert torch_gpu() == ("rocm", "gfx950", "")
    profile = probe_environment(detect_runtimes=False)
    assert (profile.device, profile.arch, profile.cuda_version) == ("rocm", "gfx950", "")
    assert "device=rocm/gfx950 " in profile.summary()
    assert package_device("cuda") == "rocm"
    assert package_device("cpu") == "cpu"
    assert profile_matches_local_host(profile)
    assert not profile_matches_local_host(TargetProfile(device="cuda", arch="sm100"))


def test_a_cuda_build_is_probed_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_gpu(monkeypatch, hip=None, capability=(10, 0), cuda="13.0")
    assert torch_gpu() == ("cuda", "sm100", "13.0")
    profile = probe_environment(detect_runtimes=False)
    assert (profile.device, profile.arch, profile.cuda_version) == ("cuda", "sm100", "13.0")
    assert package_device("cuda") == "cuda"


def test_an_explicit_device_is_not_filled_from_another_vendors_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_gpu(monkeypatch, hip="7.0", capability=(9, 5))
    profile = probe_environment(device="cuda", detect_runtimes=False)
    assert (profile.device, profile.arch, profile.cuda_version) == ("cuda", "", "")
    rocm = probe_environment(device="rocm", cuda="12.8", detect_runtimes=False)
    assert (rocm.device, rocm.arch, rocm.cuda_version) == ("rocm", "gfx950", "")
    assert merge_profile(TargetProfile(device="cuda", arch="sm100", cuda_version="13.0"), device="rocm",
                         arch="gfx950", cuda="13.0").cuda_version == ""


def test_rocm_matches_only_packages_that_list_it(tmp_path: Path) -> None:
    mi355 = TargetProfile(device="rocm", arch="gfx950")
    assert check_compat(manifest(tmp_path, ["cpu", "cuda", "rocm"]), mi355).compatible
    assert check_compat(manifest(tmp_path, ["rocm"], ["gfx950"]), mi355).compatible
    nvidia = check_compat(manifest(tmp_path, ["cuda"], ["sm100"]), mi355)
    assert not nvidia.compatible
    assert any("device 'rocm'" in r for r in nvidia.reasons)
    assert not check_compat(manifest(tmp_path, ["cpu", "cuda"]), mi355).compatible
    assert not check_compat(manifest(tmp_path, ["rocm"], ["gfx950"]), TargetProfile(device="cuda", arch="sm100")).compatible


def test_arch_distance_stays_within_a_vendor() -> None:
    assert _arch_distance("gfx950", ["gfx950"]) == 1.0
    assert _arch_distance("gfx950", ["gfx942"]) == _arch_distance("sm100", ["sm90"]) == 0.75
    assert _arch_distance("gfx950", ["sm100"]) == 0.2
    assert _arch_distance("sm100", ["gfx950"]) == 0.2
    assert _arch_distance("sm103", ["sm100"]) == 0.9


def test_the_hint_for_another_vendors_package_is_not_a_port(tmp_path: Path) -> None:
    hint = cli._near_match_hint(manifest(tmp_path, ["cuda"], ["sm100"]), TargetProfile(device="rocm", arch="gfx950"),  # pyright: ignore[reportPrivateUsage]
                                "rsinfer pkg adapt ...")
    assert "requires a CUDA GPU" in hint and "--device cuda --arch <sm>" in hint and "adapt" not in hint
    hint = cli._near_match_hint(manifest(tmp_path, ["rocm"], ["gfx950"]), TargetProfile(device="cpu"),  # pyright: ignore[reportPrivateUsage]
                                "rsinfer pkg adapt ...")
    assert "requires a ROCM GPU" in hint and "--device rocm --arch <gfx>" in hint
    near = cli._near_match_hint(manifest(tmp_path, ["rocm"], ["gfx942"]), TargetProfile(device="rocm", arch="gfx950"),  # pyright: ignore[reportPrivateUsage]
                                "rsinfer pkg adapt kernels-x")
    assert near == "port nearest package with: rsinfer pkg adapt kernels-x"
