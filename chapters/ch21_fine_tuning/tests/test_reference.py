"""The example on paper, the additions, and our TripoSG against the original program."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from flow3d.core.stages import Generator, Latent
from flow3d.finetune import triposg
from flow3d.finetune.lora import Additions, Pair, Tuned
from flow3d.finetune.prepare import copying_sign, nearest
from flow3d.flow.paths import mix, velocity_target
from flow3d.nn.set_transformer import SetTransformer

SAVED = Path(__file__).parent / "reference"
SMALL = {"channels": 4, "width": 16, "layers": 5, "heads": 2, "other": 12}


def saved(name: str, folder: Path) -> tuple[Path, dict]:
    """The weights of one part as a file, and all tensors of the original program."""
    known = load_file(SAVED / f"{name}.safetensors")
    weights = {n[4:]: v.contiguous() for n, v in known.items() if n.startswith("net.")}
    save_file(weights, folder / f"{name}.safetensors")
    return folder / f"{name}.safetensors", known


def learn(model, weights, data: torch.Tensor, steps: int, lr: float) -> list[float]:
    """Train some weights to make one object. model: a function from (x, t) to arrows."""
    optimizer, losses = torch.optim.AdamW(weights, lr=lr), []
    many = data.expand(32, -1, -1)
    for _ in range(steps):
        noise, t = torch.randn_like(many), torch.rand(len(many))
        loss = (model(mix(noise, many, t), t) - velocity_target(noise, many)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def small_net() -> SetTransformer:
    """A tiny flow network of chapter 10 that can make one object."""
    torch.manual_seed(0)
    net = SetTransformer(channels=4, width=32, layers=2, heads=2)
    learn(net, net.parameters(), torch.randn(1, 8, 4), 200, 3e-3)
    return net


def test_hand_worked_example():
    """The numbers from "Work it out on paper"."""
    pair = Pair(2, 2, rank=1)
    pair.down.weight.data = torch.tensor([[1.0, 2.0]])
    x, wanted = torch.tensor([3.0, 1.0]), torch.tensor([4.0, 1.0])
    assert pair.down(x).item() == 5
    assert (x + pair(x)).tolist() == [3, 1], "a new pair changes nothing"
    (x + pair(x) - wanted).square().sum().backward()
    assert pair.up.weight.grad.flatten().tolist() == [-10, 0]
    pair.up.weight.data -= 0.01 * pair.up.weight.grad
    assert torch.allclose(x + pair(x), torch.tensor([3.5, 1.0]))


def test_new_additions_change_nothing_and_strength_0_switches_them_off():
    net = small_net()
    x, t = torch.randn(2, 8, 4), torch.tensor([0.2, 0.7])
    before = net(x, t)
    additions = Additions(net, rank=2)
    tuned = Tuned(net, additions.names)
    assert torch.equal(tuned.use(additions)(x, t), before)
    for pair in additions.pairs:
        torch.nn.init.ones_(pair.up.weight)
    assert not torch.allclose(tuned.use(additions)(x, t), before)
    assert torch.equal(tuned.use(additions, strength=0.0)(x, t), before)
    assert torch.equal(tuned.use(None)(x, t), before)


def test_overfit_one_object():
    """The additions alone can teach the finished network another object."""
    net, other = small_net(), torch.randn(1, 8, 4)
    additions = Additions(net, rank=4)
    tuned = Tuned(net, additions.names)
    old = {n: p.clone() for n, p in net.named_parameters()}
    losses = learn(tuned.use(additions), additions.parameters(), other, 300, 1e-2)
    assert sum(losses[-20:]) < 0.65 * sum(losses[:20])
    assert all(torch.equal(p, old[n]) for n, p in net.named_parameters()), "the base is frozen"


def test_flow_network_equals_the_original(tmp_path):
    path, known = saved("flow", tmp_path)
    net = triposg.load_net(path, kind=torch.float32, **SMALL)
    ours = net(known["x"], 1 - known["sigma"], known["photo"])  # its time runs the other way
    assert torch.allclose(ours, known["answer"], atol=1e-5)


def test_autoencoder_equals_the_original(tmp_path):
    path, known = saved("shape", tmp_path)
    coder = triposg.load_shape_coder(path, size=(8, 2, 16, 2, 3, 4))
    points, normals = known["seen"].split(3, dim=-1)  # its cube goes from -1 to 1, ours to 0.5
    chosen = torch.arange(known["middle"].shape[1]).expand(len(points), -1)
    middle, spread = coder["encoder"](points / 2, normals, chosen).chunk(2, dim=-1)
    assert torch.allclose(middle, known["middle"], atol=1e-5)
    assert (spread > 0).all()
    decoder = coder["decoder"]
    ours = decoder.answer(decoder.talk(known["middle"]), known["places"] / 2) * triposg.UNITS
    assert torch.allclose(ours, -known["distance"][..., 0], atol=1e-5)


def test_training_adds_the_noise_that_the_encoder_asks_for(tmp_path, monkeypatch):
    """Without it, the loss falls fast, and the model learns something wrong."""
    path, _ = saved("flow", tmp_path)
    monkeypatch.setattr(triposg.TripoFlow, "__init__", lambda self: Generator.__init__(self))
    flow = triposg.TripoFlow()
    flow.net, flow.drop_rate = triposg.load_net(path, kind=torch.float32, **SMALL), 0.0
    flow.times = lambda count, device: torch.full((count,), 0.5)
    seen = []
    monkeypatch.setattr(triposg, "velocity_target", lambda n, d: seen.append(d) or d - n)
    middle, spread = torch.zeros(400, 7, 4), torch.tensor([0.0, 0.5, 1.0, 2.0]).expand(400, 7, 4)
    photo = torch.zeros(400, 3, 12)
    flow.loss(Latent(torch.cat([middle, spread], dim=-1)), photo)
    assert torch.allclose(seen[0].flatten(0, 1).std(0), spread[0, 0], atol=0.1)


def test_photo_encoder_equals_the_original(tmp_path):
    path, known = saved("eye", tmp_path)
    eye = triposg.load_eye(path, width=16, layers=2, heads=2)
    assert torch.allclose(eye(known["picture"]), known["tokens"], atol=1e-5)


@pytest.mark.parametrize("part", ["flow", "shape", "eye"])
def test_every_real_weight_has_a_place(part):
    """Names and sizes of the published files, without downloading them."""
    real = json.loads((SAVED / "real_names.json").read_text(encoding="utf-8"))[part]
    with torch.device("meta"):
        weights = {name: torch.empty(size) for name, size in real.items()}
        if part == "flow":
            model = triposg.TripoNet()
            ours = triposg.rename(weights, triposg.FLOW_NAMES, lambda _: 16)
        elif part == "shape":
            model = torch.nn.ModuleDict({
                "encoder": triposg.TripoEncoder(512, 8, 64, 9),
                "decoder": triposg.TripoDecoder(1024, 8, 64, 16),
            })  # fmt: skip
            names = {"decoder.blocks.16.": "decoder.ask."} | triposg.SHAPE_NAMES
            ours = triposg.rename(weights, names, lambda _: 8)
        else:
            model, ours = triposg.TripoEye(), {}
            for name, values in weights.items():
                for theirs, new in triposg.NEW_NAMES.items():
                    name = name.replace(theirs, new)
                ours[name] = values
            ours.pop("embeddings.mask_token", None)
            ours["registers"] = model.registers
    wanted = {name: tuple(p.shape) for name, p in model.state_dict().items()}
    assert {name: tuple(v.shape) for name, v in ours.items()} == wanted


def test_white_frame_centers_the_object():
    picture = torch.zeros(100, 200, 4)
    picture[20:40, 150:190] = torch.tensor([1.0, 0.0, 0.0, 1.0])
    framed = triposg.white_frame(picture)
    assert framed.shape == (3, 224, 224) and framed.dtype == torch.uint8
    assert framed[:, 112, 112].tolist() == [255, 0, 0], "the object is in the middle"
    assert framed[:, 5, 112].tolist() == [255, 255, 255], "and white is around it"
    with pytest.raises(ValueError, match="no object"):
        triposg.white_frame(torch.zeros(10, 10, 4))


def test_sign_of_copying():
    """Copies are closer to the training shapes than real objects are."""
    axis = torch.linspace(-0.5, 0.5, 16)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    ball = {r: (x**2 + y**2 + z**2).sqrt() - r for r in (0.2, 0.3, 0.45)}
    training, unseen = torch.stack([ball[0.2], ball[0.3]]), ball[0.45][None]
    assert nearest(training, training) == pytest.approx(1)
    assert copying_sign(training, training, unseen) > 0.3
    assert copying_sign(unseen, training, unseen) == pytest.approx(0)
