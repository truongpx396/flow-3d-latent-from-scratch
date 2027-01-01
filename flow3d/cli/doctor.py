"""flow3d doctor: check this computer and suggest a track."""

import argparse
import importlib.util
import platform
import shutil
import sys

PYTHONS = ((3, 12), (3, 13))
CORE = ("torch", "numpy", "safetensors", "trimesh", "skimage", "PIL", "tomli_w", "jsonschema")
GEOMETRY = ("point_cloud_utils", "igl", "fast_simplification", "xatlas", "mitsuba")
SMALLEST_GPU_GB = 22  # a "24 GB" card reports a little less


def add_options(parser: argparse.ArgumentParser) -> None:
    """This command has no options."""


def suggest_track(gpus: list[float]) -> tuple[str, str]:
    """A track and the reason, from the memory of each NVIDIA GPU in GB."""
    large = [g for g in gpus if g >= SMALLEST_GPU_GB]
    if len(large) >= 2:
        return "scale_up", f"{len(large)} GPUs with {SMALLEST_GPU_GB} GB or more"
    if large:
        return "single_gpu", "one GPU with enough memory for every full run"
    if gpus:
        return "laptop", f"the GPU has {max(gpus):.0f} GB, and full runs need 24 GB"
    return "laptop", "no NVIDIA GPU found. Every lesson still runs here at smoke size"


def run(args: argparse.Namespace) -> int:
    """Print one line per check. Exit code 3 when something required is missing."""
    failed = False

    def line(ok: bool | None, name: str, text: str) -> None:
        nonlocal failed
        failed |= ok is False
        print(f"  {'ok  ' if ok else 'FAIL' if ok is False else 'note'}  {name:<10} {text}")

    print("Checking this computer:")
    version = platform.python_version()
    line(sys.version_info[:2] in PYTHONS, "Python", f"{version} (3.12 or 3.13 is needed)")
    missing = [m for m in CORE if importlib.util.find_spec(m) is None]
    line(not missing, "packages", f"missing: {', '.join(missing)}" if missing else "all there")
    if missing:
        print("\nRun `uv sync`, then try again.")
        return 3

    import torch

    from flow3d.core.device import pick_device
    from flow3d.core.report import machine_memory_gb

    line(True, "PyTorch", torch.__version__)
    x = torch.randn(64, 64)
    device = pick_device("auto")
    try:
        close = torch.allclose((x.to(device) @ x.to(device)).cpu(), x @ x, atol=1e-3)
    except RuntimeError as problem:
        close = False
        print(f"        {problem}")
    line(close, "device", f"{device.type}, and it computes correctly" if close else device.type)
    memory, disk = machine_memory_gb(), shutil.disk_usage(".").free / 1e9
    line(True if memory >= 7.5 else None, "memory", f"{memory:.0f} GB (8 GB or more is best)")
    line(True if disk >= 5 else None, "free disk", f"{disk:.0f} GB (lessons need about 5 GB)")
    tools = [m for m in GEOMETRY if importlib.util.find_spec(m) is not None]
    if len(tools) == len(GEOMETRY):
        line(True, "3D tools", "all there")
    else:
        line(None, "3D tools", "optional, add them with: uv sync --group geometry")

    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            facts = torch.cuda.get_device_properties(i)
            gpus.append(facts.total_memory / 1e9)
            line(True, f"GPU {i}", f"{facts.name}, {gpus[-1]:.0f} GB")
    track, reason = suggest_track(gpus)
    print(f"\nSuggested track: {track} ({reason}).")
    print("Next: flow3d milestone m1")
    return 3 if failed else 0
