"""The simple generator can learn one tiny batch by heart, and makes those shapes again."""

import torch

from flow3d.core.fit import learning_rate
from flow3d.core.metrics import overlap_matrix
from flow3d.core.settings import from_dict
from flow3d.core.stages import GridField, build
from flow3d.simple.shapes import distance_grids, random_shapes


def test_overfits_two_shapes():
    s = from_dict(
        {
            "run": {"seed": 0},
            "data": {"grid": 16},
            "generator": {"width": 96, "layers": 2, "heads": 4},
            "sample": {"steps": 20},
        }
    )
    torch.manual_seed(0)
    shapes = GridField(
        torch.cat([distance_grids(random_shapes(1, 0, (f,)), 16) for f in ("ring", "box")])
    )
    coder, maker = build("autoencoder", "simple", s), build("generator", "simple", s)
    latent = coder.encode(shapes)
    batch = latent.with_tokens(latent.tokens.repeat(16, 1, 1))
    optimizer = torch.optim.AdamW(maker.parameters(), lr=3e-3)
    losses, steps = [], 500
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = learning_rate(step, steps, 3e-3, 20)
        loss = maker.loss(batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(maker.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    assert sum(losses[-20:]) < 0.1 * sum(losses[:20])
    made = coder.decode(maker.sample(None, seed=0, count=16)).values
    match = overlap_matrix(made, shapes.values)
    assert match.max(1).values.mean() > 0.9, "new shapes look like the two training shapes"
    assert len(match.argmax(1).unique()) == 2, "and both of them appear"


def test_last_sampling_step_lands_on_the_predicted_shape():
    s = from_dict({"run": {"seed": 0}, "sample": {"steps": 50}})
    maker = build("generator", "simple", s)
    del maker.net
    maker.net = lambda x, t: torch.full_like(x, 0.7)  # always predicts the same clean tokens
    maker.anchor = torch.nn.Parameter(torch.zeros(1))  # tells the sampler which device to use
    made = maker.sample(None, seed=0, count=1).tokens
    assert torch.allclose(made, torch.full_like(made, 0.7), atol=1e-4)
