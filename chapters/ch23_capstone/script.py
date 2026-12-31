"""GENERATED from chapters/ch23_capstone/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse

from flow3d.cli.speedrun import LIMITS, recipe
from flow3d.train.budget import PLANNED, generator_hours
from flow3d.train.planner import CARDS


def main(argv: list[str] | None = None) -> bool:
    """Compare the planned hours of a size with what a card can do."""
    cards = {card.name: card for card in CARDS}
    parser = argparse.ArgumentParser(description="Does the speedrun fit on this card?")
    parser.add_argument("--size", default="baseline", choices=tuple(PLANNED))
    parser.add_argument("--gpu", default="RTX 4090", choices=tuple(cards))
    parser.add_argument("--workers", type=int, help="how many cards. Default: 1, or 8 at pro size")
    args = parser.parse_args(argv)
    workers = args.workers or (8 if args.size == "pro" else 1)
    card, plan = cards[args.gpu], dict(PLANNED[args.size])
    expected = {}
    for stage, (low, high) in generator_hours(recipe(args.size), card, workers).items():
        expected[stage] = (low * high) ** 0.5  # the middle of a range with a large factor
        print(f"{stage}: {low:5.1f} to {high:5.1f} h, planned {plan[stage]} h")
    total, (hours, usd) = sum((plan | expected).values()), LIMITS[args.size]
    cost = total * workers * card.usd
    print(f"everything: about {total:.1f} h and US${cost:.0f}. Limit: {hours:g} h and US${usd:g}")
    fits = total <= hours and cost <= usd
    print("It probably fits." if fits else "It probably does not fit.")
    return fits


if __name__ == "__main__":
    main()
