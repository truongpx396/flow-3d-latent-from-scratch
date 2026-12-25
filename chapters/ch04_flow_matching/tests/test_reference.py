"""Flow matching against answers that are known exactly."""

import pytest
import torch

from flow3d.flow.guidance import drop_labels, guided
from flow3d.flow.paths import clean_from, flow_loss, mix, noise_from, velocity_target
from flow3d.flow.sampler import euler, heun
from flow3d.flow.time_sampling import middle_times, uniform_times

NOISE, DATA = torch.tensor([[0.0, 6.0]]), torch.tensor([[6.0, 3.0]])


def test_hand_worked_steps():
    """The three steps that the lesson works out on paper."""
    way = velocity_target(NOISE, DATA)
    assert way.tolist() == [[6.0, -3.0]]
    x, places = NOISE, []
    for _ in range(3):
        x = x + way / 3
        places.append(x.tolist()[0])
    assert places == [[2.0, 5.0], [4.0, 4.0], [6.0, 3.0]]


def test_path_starts_at_noise_and_ends_at_data():
    assert torch.equal(mix(NOISE, DATA, torch.tensor([0.0])), NOISE)
    assert torch.equal(mix(NOISE, DATA, torch.tensor([1.0])), DATA)
    assert mix(NOISE, DATA, torch.tensor([0.5])).tolist() == [[3.0, 4.5]]


def test_time_is_per_example_for_any_shape():
    noise, data = torch.zeros(2, 3, 4, 4), torch.ones(2, 3, 4, 4)
    x = mix(noise, data, torch.tensor([0.25, 0.75]))
    assert (x[0] == 0.25).all() and (x[1] == 0.75).all()


def test_noise_and_data_can_be_read_back_from_the_velocity():
    noise, data = torch.randn(8, 5), torch.randn(8, 5)
    t = torch.rand(8)
    x, v = mix(noise, data, t), velocity_target(noise, data)
    assert torch.allclose(noise_from(x, v, t), noise, atol=1e-5)
    assert torch.allclose(clean_from(x, v, t), data, atol=1e-5)


def bell_velocity(mean, spread):
    """The exact best velocity when the data follow a bell curve (1D, known formula)."""

    def velocity(x, t, condition=None):
        t = t[:, None]
        slope = (t * spread**2 - (1 - t)) / ((1 - t) ** 2 + t**2 * spread**2)
        return mean + slope * (x - t * mean)

    return velocity


@pytest.mark.parametrize(("sampler", "limit"), [(euler, 0.03), (heun, 0.0005)])
def test_sampling_against_the_exact_solution(sampler, limit):
    # For bell-curve data the exact end point is mean + spread * noise.
    noise = torch.linspace(-2, 2, 9)[:, None]
    made = sampler(bell_velocity(3.0, 0.5), noise, steps=100)
    assert (made - (3.0 + 0.5 * noise)).abs().max() < limit


def test_halving_the_step_halves_euler_error_and_quarters_heun_error():
    noise = torch.tensor([[1.5]], dtype=torch.float64)
    exact = 3.0 + 0.5 * noise

    def error(sampler, steps):
        return (sampler(bell_velocity(3.0, 0.5), noise, steps) - exact).abs().item()

    assert error(euler, 40) / error(euler, 80) == pytest.approx(2, rel=0.15)
    assert error(heun, 40) / error(heun, 80) == pytest.approx(4, rel=0.25)


def test_best_velocity_beats_any_other():
    torch.manual_seed(0)
    data = 3.0 + 0.5 * torch.randn(20000, 1)
    best = flow_loss(bell_velocity(3.0, 0.5), data)
    worse = flow_loss(bell_velocity(2.5, 0.5), data)
    assert best < worse


def test_middle_times_favor_the_middle():
    torch.manual_seed(0)
    even, middle = uniform_times(20000), middle_times(20000)
    for t in (even, middle):
        assert t.min() >= 0 and t.max() <= 1
        assert t.mean().item() == pytest.approx(0.5, abs=0.01)
    center = lambda t: ((t > 0.25) & (t < 0.75)).float().mean().item()  # noqa: E731
    assert center(even) == pytest.approx(0.5, abs=0.02)
    # The share of a standard bell curve between -ln 3 and +ln 3 is 0.728.
    assert center(middle) == pytest.approx(0.728, abs=0.02)


def test_guidance_by_hand():
    """Without label the arrow says 2, with label 5. Strength 3 gives 2 + 3 * (5 - 2) = 11."""

    def model(x, t, label):
        return torch.where(label[:, None] == 9, 2.0, 5.0).expand_as(x)

    x, t, label = torch.zeros(4, 2), torch.zeros(4), torch.tensor([0, 1, 2, 3])
    for strength, answer in ((0.0, 2.0), (1.0, 5.0), (3.0, 11.0)):
        assert (guided(model, nothing=9, strength=strength)(x, t, label) == answer).all()


def test_dropping_labels():
    torch.manual_seed(0)
    label = torch.zeros(10000, dtype=torch.long)
    dropped = drop_labels(label, nothing=7, rate=0.1)
    assert set(dropped.unique().tolist()) == {0, 7}
    assert (dropped == 7).float().mean().item() == pytest.approx(0.1, abs=0.01)
    assert (label == 0).all(), "the original labels stay unchanged"
