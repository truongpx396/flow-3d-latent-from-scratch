"""flow3d plan: what a budget is good for. Chapter 20 builds the planner behind it."""

import argparse

from flow3d.core.settings import SettingsError


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument(
        "--gpu", required=True, help='a card, such as "RTX 4090", or "here" to measure this one'
    )
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--hours", type=float, help="how many hours you can wait")
    budget.add_argument("--usd", type=float, help="how much money you can spend, in US dollars")
    parser.add_argument("--objects", type=int, required=True, help="how many 3D objects you have")
    parser.add_argument(
        "--goal",
        choices=("narrow", "general"),
        default="narrow",
        help="narrow: one kind of object. general: all kinds",
    )
    parser.add_argument("--workers", type=int, default=1, help="how many cards share the work")
    parser.add_argument("--usd-per-hour", type=float, help="your real price for one card")


def this_computer():
    """The device of this computer as a card. Its speed is measured, so the range is smaller."""
    import torch

    from flow3d.core.device import pick_device
    from flow3d.core.report import machine_memory_gb
    from flow3d.train.planner import Card, measured_speed

    device, memory = pick_device("auto"), machine_memory_gb()
    if device.type == "cuda":
        memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"Measuring the speed of this computer ({device.type}) ...", flush=True)
    size = (192, 4, 64, 32) if device.type == "cpu" else (576, 8, 512, 4)
    _, speed = measured_speed(*size, device=device)
    print(f"  {speed / 1e12:.2f} million million operations per second")
    return Card("this computer", memory, speed, 0.0, share=(0.5, 1.0))


def find_card(name: str):
    """A card of the list. Small and capital letters and spaces do not matter."""
    from flow3d.train.planner import CARDS

    if name.lower() == "here":
        return this_computer()

    def plain(text: str) -> str:
        """Only small letters and numbers."""
        return "".join(c for c in text.lower() if c.isalnum())

    for card in CARDS:
        if plain(name) in (plain(card.name), plain(card.name).removeprefix("rtx")):
            return card
    known = ", ".join(card.name for card in CARDS)
    raise SettingsError(f"unknown card {name!r}. Known cards: {known}, or here")


NEXT = {
    "use": "docs/decision-guides.md compares finished open models",
    "fine-tune": "chapter 21, chapters/ch21_fine_tuning",
    "build": "train a small and a middle size first, and compare their loss (chapter 20)",
}


def run(args: argparse.Namespace) -> int:
    """Print one plan."""
    from flow3d.train.planner import KEEP_BACK, plan

    budget = args.hours if args.usd is None else args.usd
    if budget <= 0 or args.workers < 1 or args.objects < 0:
        raise SettingsError("the budget and the workers must be more than 0")
    card = find_card(args.gpu)
    price = card.usd if args.usd_per_hour is None else args.usd_per_hour
    if args.usd is not None and price <= 0:
        raise SettingsError("this computer costs nothing per hour: give --hours, not --usd")
    hours = args.hours if args.usd is None else args.usd / price / args.workers
    p = plan(card, hours, args.objects, args.goal, args.workers)
    print(f"\nBudget: {hours:.0f} hours with {args.workers} x {card.name}, "
          f"and {KEEP_BACK:.0%} of it kept back for mistakes")  # fmt: skip
    print(f"Plan:   {p.way}\n  why:     {p.why}")
    if p.way == "build":
        heads = p.width // 64
        print(f"  size:    generator.width={p.width} generator.layers={p.layers} "
              f"generator.heads={heads}")  # fmt: skip
        print(f"  data:    at least {p.objects:,} objects")
        print(f"  batch:   {64 // p.accumulate} x train.accumulate={p.accumulate}")
        print(f"  memory:  about {p.memory_gb:.0f} GB on each card")
    if p.way != "use":
        low, high = p.hours
        print(f"  time:    {low:.1f} to {high:.1f} hours")
        if price:
            total = price * args.workers
            print(f"  cost:    US${low * total:.2f} to US${high * total:.2f}, "
                  f"at US${price:.2f} per hour and card")  # fmt: skip
        print("  These are rules of thumb. Small tests must confirm them before the full run.")
    print(f"  next:    {NEXT[p.way]}")
    return 0
