"""Count the active cells of real furniture (T102): each one is a token of the detail flow model.

    python dev/trials/tokens.py --data downloads/tokens

The time of a training step grows with the number of tokens, so these counts decide how many
samples the one-GPU budget can afford (research R7 and R8).
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from dev.trials.data import FOLDER, GROUPS, object_list, ready, shape_file
from flow3d.core.metrics import average_with_range

DETAILS = (256, 128)
WEIGHTS = 63e6  # of the detail flow model
SPEED = 25e12  # useful calculations per second on the 24 GB GPU: the estimate of research R8


def count(path: Path) -> dict[int, int]:
    """Active cells of one prepared object at both levels of detail, without loading the bands."""
    with safe_open(str(path), framework="pt") as f:
        return {n: f.get_slice(f"cells_{n}").get_shape()[0] for n in DETAILS}


def samples(tokens: float, hours: float) -> float:
    """How many training samples fit into some hours, with the rule of thumb of research R8."""
    return hours * 3600 * SPEED / (6 * WEIGHTS * tokens)


def main() -> int:
    """Print the table for research.md."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=FOLDER)
    args = parser.parse_args()
    rows, shapes = ready(args.data), Counter()
    for group, _ in {(r.group, r.twin) for r in object_list(args.data)}:
        shapes[group] += 1  # different shapes in the whole set
    found = {n: defaultdict(list) for n in DETAILS}
    for row in rows:
        for n, cells in count(shape_file(args.data, row.id)).items():
            found[n][row.group].append(cells)
    for n in DETAILS:
        print(f"\nDetail {n}: active cells of {n // 8} x {n // 8} x {n // 8}\n")
        print("| Group | Objects | Middle | 9 of 10 are below | Largest |")
        print("|---|---|---|---|---|")
        for group in GROUPS:
            x = torch.tensor(found[n][group], dtype=torch.float64)
            if len(x):
                middle, high = x.quantile(0.5).item(), x.quantile(0.9).item()
                print(f"| {group} | {len(x)} | {middle:,.0f} | {high:,.0f} | {x.max():,.0f} |")
        # The sample has the same size for each group, but the whole set does not.
        total = sum(shapes[g] for g in found[n])
        average = sum(shapes[g] / total * sum(x) / len(x) for g, x in found[n].items())
        every = torch.tensor([c for x in found[n].values() for c in x], dtype=torch.float64)
        spread = average_with_range(every)
        print(f"\nAverage {average:,.0f}, weighted by group size.")
        print(
            f"Plain average {spread['mean']:,.0f} ({spread['low']:,.0f} to {spread['high']:,.0f})."
        )
        for limit in (2048, 4096, 8192):
            print(f"At most {limit} tokens: {(every <= limit).double().mean():.0%} of the objects")
        print(f"8 hours of detail training: about {samples(average, 8) / 1e6:.2f} million samples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
