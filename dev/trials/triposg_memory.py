"""Does a fine-tuning of TripoSG fit into 24 GB? (T211)

    uv run python dev/trials/triposg_memory.py                       # 100 steps, 2048 tokens
    uv run python dev/trials/triposg_memory.py --tokens 512 --batch 4

It loads the real weights once (8 GB of downloads), trains LoRA additions on random data, and
prints the most memory that was used. Random data is fine here: the memory does not depend on it.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flow3d.core.device import pick_device, set_seed  # noqa: E402
from flow3d.core.settings import load  # noqa: E402
from flow3d.core.stages import Latent, build  # noqa: E402
from flow3d.train.precision import lower_precision  # noqa: E402

CONFIG = "chapters/ch21_fine_tuning/configs/full.toml"


def used_gb(device: torch.device) -> float:
    """The most memory so far on a card, or the memory in use on a Mac."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    return torch.mps.driver_allocated_memory() / 1e9 if device.type == "mps" else 0.0


def main() -> None:
    """Train, and print one line for the logbook."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--keep-all", action="store_true", help="no gradient checkpointing")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = pick_device(args.device)
    save = str(not args.keep_all).lower()
    changes = [f"autoencoder.latent_tokens={args.tokens}", f"finetune.rank={args.rank}"]
    settings = load(CONFIG, [*changes, f"speed.grad_checkpointing={save}"])
    set_seed(0)
    model = build("generator", "lora_flow", settings).to(device)
    additions = model.additions
    optimizer = torch.optim.AdamW(additions.parameters(), lr=1e-4)
    data = Latent(torch.randn(args.batch, args.tokens, 128, device=device))  # middle, spread
    photo = torch.randn(args.batch, 257, 1024, device=device)
    print(f"{sum(p.numel() for p in additions.parameters()):,} weights to train")
    most, start = 0.0, time.perf_counter()
    for step in range(args.steps):
        if step == 1:
            start = time.perf_counter()
        optimizer.zero_grad()
        with lower_precision(device, "bf16"):
            loss = model.loss_with(additions, data, photo)
        loss.backward()
        optimizer.step()
        most = max(most, used_gb(device))
    seconds = (time.perf_counter() - start) / max(1, args.steps - 1)
    kind = f"{args.tokens} tokens, batch {args.batch}, checkpointing {not args.keep_all}"
    print(f"{kind}: {most:.1f} GB at most, {seconds:.2f} s for each step, loss {loss.item():.3f}")


if __name__ == "__main__":
    main()
