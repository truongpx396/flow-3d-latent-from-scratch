"""Learners see what a run needs, and can stop before it starts."""

from pathlib import Path

import pytest
import torch.nn as nn

from flow3d.core.estimate import Declined, Estimate, NotEnoughDisk, confirm, from_steps

quiet = {"say": lambda _: None}


def test_minutes_and_dollars():
    e = from_steps(0.6, 6000, nn.Linear(10, 10), 0, usd_per_hour=0.5)
    assert e.minutes == pytest.approx(60) and e.usd == pytest.approx(0.5)


def test_short_free_run_starts_without_a_question():
    confirm(Estimate(5, 1, 0.01), Path("."), ask=lambda _: pytest.fail("asked"), **quiet)


def test_long_or_paid_run_asks_first():
    for e in (Estimate(60, 1, 0.01), Estimate(5, 1, 0.01, usd=2)):
        with pytest.raises(Declined):
            confirm(e, Path("."), ask=lambda _: "", **quiet)
        confirm(e, Path("."), ask=lambda _: "y", **quiet)
        confirm(e, Path("."), yes=True, ask=lambda _: pytest.fail("asked"), **quiet)


def test_full_disk_stops_even_with_yes():
    with pytest.raises(NotEnoughDisk, match="--runs"):
        confirm(Estimate(1, 1, 1e9), Path("folder/that/does/not/exist"), yes=True, **quiet)


def test_every_need_is_shown():
    lines = "\n".join(Estimate(200, 3.2, 0.5, usd=1.5).lines())
    for text in ("3.3 h", "3.2 GB", "0.50 GB", "US$1.50"):
        assert text in lines
