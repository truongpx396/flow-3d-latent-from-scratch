"""Make the small reference for the tests of chapter 21 with the original TripoSG code.

The original code needs other packages, so this runs in its own environment, outside the project:

    git clone https://github.com/VAST-AI-Research/TripoSG
    uv venv ref
    uv pip install -p ref/bin/python torch diffusers==0.32.2 transformers==4.49.0
    uv pip install -p ref/bin/python einops safetensors
    ref/bin/python dev/trials/triposg_reference.py TripoSG chapters/ch21_fine_tuning/tests/reference

It builds tiny networks with random weights, runs them once, and saves weights, inputs and answers.
Last run: 2026-12-27 with diffusers 0.32.2, transformers 4.49.0 and PyTorch 2.16.0.
"""

import sys
import types
from pathlib import Path

import torch
from safetensors.torch import save_file


def main(source: Path, out: Path) -> None:
    """Write flow, shape and eye, each with weights and one answer."""
    sys.path.insert(0, str(source))
    # The encoder picks its points with this package. We hand it the points, so we do not need it.
    sys.modules["torch_cluster"] = types.SimpleNamespace(fps=None)
    from transformers import Dinov2Config, Dinov2Model
    from triposg.models.autoencoders.autoencoder_kl_triposg import TripoSGVAEModel
    from triposg.models.transformers.triposg_transformer import TripoSGDiTModel

    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    size = {"num_attention_heads": 2, "in_channels": 4, "cross_attention_dim": 12}
    flow = TripoSGDiTModel(width=16, num_layers=5, **size).eval()
    x, photo = torch.randn(2, 6, 4), torch.randn(2, 5, 12)
    sigma = torch.tensor([0.9, 0.25])
    with torch.no_grad():
        answer = flow(x, sigma * 1000, encoder_hidden_states=photo, return_dict=False)[0]
    weights = {f"net.{k}": v for k, v in flow.state_dict().items()}
    save_file(weights | {"x": x, "photo": photo, "sigma": sigma, "answer": answer},
              out / "flow.safetensors")  # fmt: skip

    coder = TripoSGVAEModel(
        in_channels=3, latent_channels=4, num_attention_heads=2, width_encoder=8, width_decoder=16,
        num_layers_encoder=2, num_layers_decoder=3, embedding_type="frequency", embed_frequency=8,
        embed_include_pi=False,
    ).eval()  # fmt: skip
    points = torch.nn.functional.normalize(torch.randn(2, 40, 3), dim=-1)
    seen = torch.cat([points * 0.8, points], dim=-1)
    coder._sample_features = lambda x, count, seed: x[:, :count]
    places = torch.rand(2, 9, 3) * 2 - 1
    with torch.no_grad():
        middle = coder.encode(seen, num_tokens=7).latent_dist.mode().contiguous()
        distance = coder.decode(middle, places).sample.contiguous()
    weights = {f"net.{k}": v for k, v in coder.state_dict().items()}
    save_file(weights | {"seen": seen, "middle": middle, "places": places, "distance": distance},
              out / "shape.safetensors")  # fmt: skip

    sizes = {"hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2}
    eye = Dinov2Model(Dinov2Config(image_size=518, patch_size=14, **sizes)).eval()
    picture = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    spread = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.no_grad():
        tokens = eye((picture / 255 - mean) / spread).last_hidden_state
    weights = {f"net.{k}": v for k, v in eye.state_dict().items()}
    save_file(weights | {"picture": picture, "tokens": tokens}, out / "eye.safetensors")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
