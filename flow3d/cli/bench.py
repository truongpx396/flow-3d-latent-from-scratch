"""flow3d bench: measure every efficiency technique on this machine (chapter 08)."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import torch

from flow3d.core.device import pick_device
from flow3d.core.settings import from_dict

SIZES = {  # shapes per step, and the flow model: width, blocks and heads
    "tiny": (4, 48, 2, 4),
    "small": (64, 128, 4, 4),
    "medium": (64, 768, 12, 12),  # needs about 10 GB, for a card with 16 GB
    "large": (256, 768, 12, 12),  # needs about 20 GB, for a card with 24 GB
}


@dataclass
class Row:
    """One line of the table."""

    name: str
    seconds: float  # for one training step
    megabytes: float  # kept for the backward pass
    same_loss: bool  # as the simple version, up to rounding
    note: str = ""


@dataclass
class Tools:
    """Which tools are switched on."""

    saved_codes: bool = False
    fast_attention: bool = False
    half: str = ""  # "bf16" or "fp16"
    compile: bool = False
    checkpointing: bool = False


class Work:
    """One training step of a latent flow model, with or without each tool."""

    def __init__(self, device: torch.device, size: str):
        from flow3d.core.stages import GridField, build
        from flow3d.simple.toy_furniture import furniture_grids, random_furniture

        self.count, width, layers, heads = SIZES[size]
        self.device = device
        self.settings = from_dict(
            {
                "run": {"seed": 0},
                "autoencoder": {"name": "dense", "latent_channels": 8, "width": 32},
                "generator": {"name": "dense_flow", "width": width, "layers": layers}
                | {"heads": heads, "predict": "velocity"},
            }
        )
        torch.manual_seed(0)
        self.furniture = random_furniture(self.count, seed=0)
        self.coder = build("autoencoder", "dense", self.settings).to(device)
        self.coder.eval().requires_grad_(False)

        def codes():
            """Work out the codes of the batch from the parts of each object."""
            grids = GridField(furniture_grids(self.furniture, 32).to(device))
            return self.coder.encode(grids)

        self.codes, self.saved = codes, codes()
        self.weights = None

    def model(self, tools: Tools):
        """A new flow model. All of them share one set of weights, or a large one would not fit."""
        from flow3d.core.stages import build
        from flow3d.train.precision import checkpoint_blocks, compile_blocks

        torch.manual_seed(1)
        model = build("generator", "dense_flow", self.settings)
        with torch.no_grad():  # leave the all-zero start, so that every part has work to do
            for p in model.parameters():
                p += 0.01 * torch.randn_like(p)
        if self.weights is None:
            self.weights = model.to(self.device).state_dict()
        model.load_state_dict(self.weights, assign=True)
        if tools.checkpointing:
            checkpoint_blocks(model)
        return compile_blocks(model) if tools.compile else model

    def loss(self, model, tools: Tools, backward: bool = False) -> torch.Tensor:
        """The loss of one step, always with the same noise, and maybe its gradients.

        The backward pass runs in here, because checkpointing calculates each block again. It must
        do so in the same way as the first time.
        """
        from contextlib import nullcontext

        from torch.nn.attention import SDPBackend, sdpa_kernel

        from flow3d.train.precision import lower_precision

        torch.manual_seed(2)
        plain = nullcontext() if tools.fast_attention else sdpa_kernel(SDPBackend.MATH)
        latent = self.saved if tools.saved_codes else self.codes()
        with plain, lower_precision(self.device, tools.half or "fp32"):
            loss = model.loss(latent)
            if backward:
                loss.backward()
            return loss


def variants(device: torch.device, say: Callable) -> list[tuple[str, Tools, str]]:
    """The simple step, each tool alone, and all useful tools together, with a note for each."""
    from flow3d.train.precision import compile_problem, fast_format

    half = fast_format(device).replace("fp32", "")
    problem = compile_problem()
    out = [("simple step", Tools(), ""), ("saved codes", Tools(saved_codes=True), "")]
    out.append(("built-in attention", Tools(fast_attention=True), ""))
    if half:
        out.append((half, Tools(half=half), ""))
    else:
        say(f"skipping half precision: {device.type} has no fast version of it")
    if problem:
        say(f"skipping compiling: {problem}")
    else:
        out.append(("compiled blocks", Tools(compile=True), ""))
    out.append(("checkpointing", Tools(checkpointing=True), "saves memory, costs time"))
    best = Tools(saved_codes=True, fast_attention=True, half=half, compile=not problem)
    return [*out, ("all for speed", best, "")]


def fitting_size(device: torch.device) -> str:
    """The largest size that fits into the memory of this computer's graphics card."""
    if device.type != "cuda":
        return "small"
    memory = torch.cuda.get_device_properties(device).total_memory / 1e9
    return "large" if memory > 22 else "medium" if memory > 12 else "small"


def measure(
    device: str = "auto", size: str = "small", say: Callable = print, rounds: int = 12
) -> list[Row]:
    """One row for each variant of the step.

    All variants take turns. If another program slows the computer down for a while, it hits all
    of them. The fastest try of each one counts.
    """
    from flow3d.train.profile import kept_bytes, seconds

    where, every = pick_device(device), []
    work = Work(where, size)
    for name, tools, note in variants(where, say):
        model = work.model(tools)
        value = work.loss(model, tools, backward=True).item()  # compiles, if needed
        model.zero_grad()  # only one model at a time has gradients
        kept = kept_bytes(model, lambda m=model, t=tools: work.loss(m, t)) / 1e6
        every.append((Row(name, float("inf"), kept, True, note), model, tools, value))
    say(f"measuring {len(every)} variants, {rounds} rounds")
    for _ in range(rounds):
        for row, model, tools, _ in every:
            took = seconds(lambda m=model, t=tools: work.loss(m, t, backward=True), 1, where)
            model.zero_grad()
            row.seconds = min(row.seconds, took)
    for row, _, _, value in every:
        row.same_loss = abs(value / every[0][3] - 1) < 0.02
    return [row for row, *_ in every]


def print_table(rows: list[Row]) -> None:
    """The rows as text."""
    first = rows[0]
    print(f"{'':19} {'s per step':>10} {'speed':>6} {'MB kept':>8} {'same loss':>9}")
    for row in rows:
        speed = f"{first.seconds / row.seconds:.1f}x"
        same = "yes" if row.same_loss else "NO"
        words = f"{row.name:19} {row.seconds:10.3f} {speed:>6} {row.megabytes:8.0f} {same:>9}"
        print(f"{words}  {row.note}".rstrip())


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    from flow3d.cli.common import add_device

    add_device(parser)
    parser.add_argument(
        "--size",
        default="auto",
        choices=("auto", *SIZES),
        help="how large the measured model is (default: what fits on your NVIDIA card, else small)",
    )


def run(args: argparse.Namespace) -> int:
    """Measure, print, and fail when a tool changes the result."""
    device = pick_device(args.device)
    size = fitting_size(device) if args.size == "auto" else args.size
    rows = measure(device.type, size)
    print()
    print_table(rows)
    if not all(row.same_loss for row in rows):
        print("\nAt least one tool changed the loss. Do not use it before you know why.")
        return 3
    return 0
