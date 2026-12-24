# Contract: Settings Files

Settings are TOML files loaded into typed Python classes. Comments are encouraged, because learners read these files.

```toml
extends = "full.toml"            # optional, one level only

[run]
name = "m3-image-to-3d"
size = "baseline"                # smoke | baseline | pro | custom
seed = 0

[data]
source = "pack"                  # formula | mesh_folder | pack
pack = "furniture-baseline"
categories = ["chair", "sofa"]

[autoencoder]
name = "vecset"                  # simple | dense | vecset | sparse
latent_tokens = 512
latent_channels = 32

[generator]
name = "vecset_flow"             # simple | dense_flow | vecset_flow | two_stage | few_step
width = 512
layers = 12
heads = 8
predict = "velocity"             # velocity | clean
time_sampling = "middle"         # middle | uniform

[condition]
image_encoder = "reused:dinov2-small"   # or "scratch:tiny"
drop_rate = 0.1                  # needed for guidance

[train]
stage = "generator"              # autoencoder | generator | materials | splats | distill
max_minutes = 720
batch_size = 32
save_every_minutes = 15
overfit_first = true             # prove the model can learn one tiny batch

[optim]
name = "adamw"                   # adamw | muon
lr = 1e-4

[speed]
precision = "bf16"               # fp32 | bf16
compile = true
grad_checkpointing = false

[sample]
steps = 25
guidance = 3.0
```

## Rules

- Unknown names and wrong types are errors.
- `run.seed` is required. The final settings are saved beside every checkpoint.
- `reused:` parts must be listed in `flow3d/components.toml`.
- `predict = "clean"` still computes the loss on velocity, so results can be compared.
- `save_every_minutes` must be 15 or less.
- `width` must divide evenly by `heads`.
- A smoke file must not need a download or a GPU.
- The numbers above show the format. They are not tuned values.
