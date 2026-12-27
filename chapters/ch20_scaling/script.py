"""GENERATED from chapters/ch20_scaling/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse

from flow3d.train.distributed import practice, run_team


def main(argv: list[str] | None = None) -> dict[int, float]:
    """Time the same training with one worker and with several."""
    parser = argparse.ArgumentParser(description="How much faster is a team?")
    parser.add_argument("--workers", type=int, default=2, help="how many programs or cards")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--width", type=int, default=128, help="a multiple of 4")
    parser.add_argument("--batch", type=int, default=32, help="for the whole team")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)
    size, times, models = (args.width, args.batch, args.steps, args.device), {}, {}
    for count in (1, args.workers):
        times[count], models[count] = run_team(practice, count, args.device, *size)
        print(f"{count} worker(s): {times[count] * 1000:.1f} ms for one step")
    print(f"{times[1] / times[args.workers]:.2f} times as fast")
    print(f"largest difference: {(models[1] - models[args.workers]).abs().max():.1e}")
    return times


if __name__ == "__main__":
    main()
