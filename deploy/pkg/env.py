"""Target hardware & software profile probing and exact vs. near-match compatibility checks."""

from __future__ import annotations

import importlib.util
import platform
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from . import RSINFER_CORE_VERSION
from .manifest import PackageManifest
from .versioning import version_matches as _pep440_version_matches

KNOWN_RUNTIMES = (
    "triton",
    "flashinfer",
    "tilelang",
    "mooncake",
    "aiter",
    "mori",
    "flydsl",
)
"""Baseline accelerator runtimes probed even before a package catalog is loaded; additional
package-declared ``compat.python_packages`` are probed dynamically via ``probe_runtime_packages``
and ``augment_profile_runtimes``."""


GPU_DEVICES = ("cuda", "rocm")
"""Package-level GPU devices: ``cuda`` (NVIDIA, arch ``sm<NN>``) and ``rocm`` (AMD, arch ``gfx<NNN>``).
PyTorch names both ``cuda``; packages tell them apart, because their kernels do not run on each other's
GPUs. ``cuda_version`` is the CUDA toolkit's and stays empty on ``rocm``."""


def torch_gpu() -> tuple[str, str, str] | None:
    """This host's first GPU as a package device: ``(device, arch, cuda_version)``, or ``None`` without
    one. A ROCm build of torch reports its GPUs as ``cuda`` devices with ``torch.version.hip`` set, and
    a compute capability that is not an SM arch (9.5 on MI355X): the arch is the ``gfx`` name instead."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        if getattr(torch.version, "hip", None):
            name = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or "")
            return "rocm", name.split(":")[0].strip().lower(), ""
        major, minor = torch.cuda.get_device_capability(0)
        return "cuda", f"sm{major}{minor}", str(torch.version.cuda or "")
    except Exception:  # noqa: BLE001
        return None


def package_device(torch_device: str) -> str:
    """The package device for an engine started on torch device ``torch_device`` (``serve --device``):
    ``cuda`` on an AMD GPU is ``rocm``."""
    if torch_device.lower() == "cuda":
        gpu = torch_gpu()
        if gpu is not None:
            return gpu[0]
    return torch_device.lower()


@dataclass(frozen=True)
class TargetProfile:
    """Hardware and runtime capabilities of the target engine environment."""

    rsinfer_version: str = RSINFER_CORE_VERSION
    python_version: str = ""
    os_name: str = ""
    device: str = "cpu"
    arch: str = ""
    cuda_version: str = ""
    runtimes: frozenset[str] = frozenset()

    def summary(self) -> str:
        dev = f"{self.device}/{self.arch}" if self.arch else self.device
        if self.cuda_version:
            dev += f"/cu{self.cuda_version}"
        rt = ",".join(sorted(self.runtimes)) if self.runtimes else "none"
        return f"rsinfer={self.rsinfer_version} device={dev} py={self.python_version} runtimes=[{rt}]"


@dataclass(frozen=True)
class CompatCheck:
    """Result of checking one package against a ``TargetProfile``."""

    compatible: bool
    reasons: tuple[str, ...] = ()
    near_match_score: float = 1.0
    """1.0 = exact match; 0.0..0.99 = near-match similarity for Tier-2 Agent porting."""


def _version_matches(version: str, spec: str) -> bool:
    if not spec.strip():
        return True
    try:
        return _pep440_version_matches(version, spec)
    except ValueError:
        return False


_ARCH = re.compile(r"^(sm|gfx)([0-9a-f]+)$")


def _arch_number(family: str, digits: str) -> int:
    """``sm`` archs are decimal; a ``gfx`` name is a major generation then two hex digits (``gfx90a``):
    scaled so that ``gfx942`` and ``gfx950`` are as near as ``sm90`` and ``sm100``."""
    if family == "sm":
        return int(digits) if digits.isdigit() else -1
    if len(digits) < 3:
        return -1
    try:
        return int(digits[:-2]) * 100 + int(digits[-2:], 16)
    except ValueError:
        return -1


def _arch_distance(target_arch: str, supported: Sequence[str]) -> float:
    """Estimate proximity between GPU architectures (e.g. ``sm103`` vs ``sm100`` -> high similarity).
    Archs of different vendors (``sm*`` vs ``gfx*``) are never near: their kernels do not port."""
    m_t = _ARCH.match(target_arch.lower())
    if not m_t:
        return 0.4
    t_num = _arch_number(m_t.group(1), m_t.group(2))
    best = 0.2
    for arch in supported:
        m_s = _ARCH.match(arch.lower())
        if not m_s or m_s.group(1) != m_t.group(1) or t_num < 0:
            continue
        s_num = _arch_number(m_s.group(1), m_s.group(2))
        if s_num < 0:
            continue
        diff = abs(t_num - s_num)
        if diff == 0:
            return 1.0
        if diff <= 5:
            best = max(best, 0.90)
        elif diff <= 15:
            best = max(best, 0.75)
        else:
            best = max(best, 0.50)
    return best


def check_compat(pkg: PackageManifest, profile: TargetProfile) -> CompatCheck:
    """Evaluate whether ``pkg`` is an exact match for ``profile`` or a Tier-2 near-match."""
    reasons: list[str] = []
    score = 1.0
    c = pkg.compat

    if not _version_matches(profile.rsinfer_version, c.rsinfer):
        reasons.append(f"rsinfer {profile.rsinfer_version} does not satisfy {c.rsinfer!r}")
        score *= 0.4
    if profile.python_version and not _version_matches(profile.python_version, c.python):
        reasons.append(f"python {profile.python_version} does not satisfy {c.python!r}")
        score *= 0.5
    if c.devices and profile.device not in c.devices:
        reasons.append(f"device {profile.device!r} not in supported {list(c.devices)}")
        score *= 0.25
    if c.archs:
        if not profile.arch:
            reasons.append(f"requires GPU arch in {list(c.archs)} (target arch unspecified)")
            score *= 0.6
        elif profile.arch.lower() not in {a.lower() for a in c.archs}:
            reasons.append(f"arch {profile.arch!r} not in supported {list(c.archs)}")
            score *= _arch_distance(profile.arch, c.archs)
    if c.cuda:
        if not profile.cuda_version:
            reasons.append(f"requires CUDA {c.cuda!r} (target CUDA version unspecified)")
            score *= 0.7
        elif not _version_matches(profile.cuda_version, c.cuda):
            reasons.append(f"CUDA {profile.cuda_version} does not satisfy {c.cuda!r}")
            score *= 0.75
    missing_rt = [rt for rt in c.python_packages if rt not in profile.runtimes]
    if missing_rt:
        reasons.append(f"missing runtime package(s): {', '.join(missing_rt)}")
        score *= 0.7

    return CompatCheck(compatible=not reasons, reasons=tuple(reasons), near_match_score=round(score, 3))


def probe_runtime_packages(names: Iterable[str]) -> frozenset[str]:
    """Return the subset of Python package/module names in ``names`` importable in this interpreter."""
    found: set[str] = set()
    for raw in names:
        mod = raw.strip()
        if not mod or mod in found:
            continue
        try:
            if importlib.util.find_spec(mod) is not None:
                found.add(mod)
        except Exception:  # noqa: BLE001
            pass
    return frozenset(found)


def profile_matches_local_host(profile: TargetProfile) -> bool:
    """Whether ``profile`` targets this host's OS and device (safe to probe local Python runtimes)."""
    if profile.os_name and profile.os_name.lower() != platform.system().lower():
        return False
    local_device = "cpu"
    if profile.device.lower() != "cpu":
        gpu = torch_gpu()
        if gpu is not None:
            local_device = gpu[0]
    return profile.device.lower() == local_device


def augment_profile_runtimes(
    profile: TargetProfile,
    packages: Iterable[PackageManifest],
    *,
    detect_runtimes: bool = True,
    without_runtimes: Sequence[str] = (),
) -> TargetProfile:
    """Extend ``profile.runtimes`` by probing any ``compat.python_packages`` declared by ``packages``."""
    if not detect_runtimes:
        return profile
    excluded = {r.strip() for r in without_runtimes if r.strip()}
    candidates = {
        rt.strip()
        for pkg in packages
        for rt in pkg.compat.python_packages
        if rt.strip() and rt.strip() not in profile.runtimes and rt.strip() not in excluded
    }
    if not candidates:
        return profile
    detected = probe_runtime_packages(candidates)
    if not detected:
        return profile
    return TargetProfile(
        rsinfer_version=profile.rsinfer_version,
        python_version=profile.python_version,
        os_name=profile.os_name,
        device=profile.device,
        arch=profile.arch,
        cuda_version=profile.cuda_version,
        runtimes=profile.runtimes | detected,
    )


def probe_environment(
    *,
    device: str | None = None,
    arch: str | None = None,
    cuda: str | None = None,
    with_runtimes: Sequence[str] = (),
    without_runtimes: Sequence[str] = (),
    detect_runtimes: bool = True,
    extra_runtimes_to_probe: Sequence[str] = (),
) -> TargetProfile:
    """Probe the current host's Python, GPU (CUDA SM arch, or ROCm gfx arch) and optional accelerator
    runtimes. An explicit ``device`` overrides the probe; the probed arch and CUDA version fill what is
    not given only when the probe found that same device."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    os_name = platform.system().lower()
    detected_device = "cpu"
    detected_arch = ""
    cuda_ver = ""

    if device is None or (device in GPU_DEVICES and (arch is None or cuda is None)):
        gpu = torch_gpu()
        if gpu is not None and (device is None or device == gpu[0]):
            detected_device, detected_arch, cuda_ver = gpu

    final_device = (device or detected_device).lower()
    if final_device == "cpu":
        final_arch = ""
        final_cuda = ""
    else:
        final_arch = (arch if arch is not None else detected_arch).lower()
        final_cuda = "" if final_device == "rocm" else (cuda if cuda is not None else cuda_ver).strip()

    runtimes: set[str] = set()
    if detect_runtimes:
        runtimes.update(probe_runtime_packages((*KNOWN_RUNTIMES, *extra_runtimes_to_probe)))
    runtimes.update(r.strip() for r in with_runtimes if r.strip())
    runtimes.difference_update(r.strip() for r in without_runtimes if r.strip())

    return TargetProfile(
        rsinfer_version=RSINFER_CORE_VERSION,
        python_version=py_ver,
        os_name=os_name,
        device=final_device,
        arch=final_arch,
        cuda_version=final_cuda,
        runtimes=frozenset(runtimes),
    )


def merge_profile(
    base: TargetProfile,
    *,
    device: str | None = None,
    arch: str | None = None,
    cuda: str | None = None,
    with_runtimes: Sequence[str] = (),
    without_runtimes: Sequence[str] = (),
    clear_runtimes: bool = False,
) -> TargetProfile:
    """Apply explicit field-level CLI overrides onto a workspace's locked ``TargetProfile``."""
    final_device = (device if device is not None else base.device).lower()
    if final_device == "cpu":
        final_arch = ""
        final_cuda = ""
    else:
        final_arch = (arch if arch is not None else base.arch).lower()
        final_cuda = "" if final_device == "rocm" else (cuda if cuda is not None else base.cuda_version).strip()
    runtimes = set() if clear_runtimes else set(base.runtimes)
    runtimes.update(r.strip() for r in with_runtimes if r.strip())
    runtimes.difference_update(r.strip() for r in without_runtimes if r.strip())
    return TargetProfile(
        rsinfer_version=base.rsinfer_version or RSINFER_CORE_VERSION,
        python_version=base.python_version,
        os_name=base.os_name,
        device=final_device,
        arch=final_arch,
        cuda_version=final_cuda,
        runtimes=frozenset(runtimes),
    )
