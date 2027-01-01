# Contract: Settings Files

Settings are TOML files loaded into typed Python classes. Comments are encouraged, because learners read these files.

```toml
extends = "full.toml"            # optional, at most two levels

[run]
name = "m3-image-to-3d"
size = "baseline"                # smoke | baseline | pro | custom
seed = 0

[data]
source = "pack"                  # formula | toy_furniture | mesh_folder | pack | bands |
                                # painted_furniture | painted_bands
pack = "furniture-baseline"
categories = ["chair", "sofa"]
grid = 256                       # cells per side of the distance grid
train_shapes = 4000              # how many shapes to make; only for "formula" and "toy_furniture"
test_shapes = 256
folder = ""                      # only for "mesh_folder"

[autoencoder]
name = "vecset"                  # simple | dense | vecset | sparse | materials
latent_tokens = 512
latent_channels = 32
width = 512                      # size of the network
layers = 8                       # only "vecset": blocks in the decoder
points = 4096                    # only "vecset": surface points that the encoder sees
from_run = ""                    # take the trained autoencoder of this run folder

[generator]
name = "vecset_flow"             # simple | dense_flow | vecset_flow | photo_flow | two_stage |
                                # three_stage | few_step | lora_flow
width = 512
layers = 12
heads = 8
predict = "velocity"             # velocity | clean
time_sampling = "middle"         # middle | uniform
grow_from = 0                    # only vector sets: start with this many vectors. 0 means all
pack = 1                         # only staged generators: 2 joins 2 x 2 x 2 tokens of the detail

[structure]                      # only for "two_stage" and "three_stage"; [generator] then describes the detail model
grid = 32                        # cells per side of the rough structure
latent_grid = 8
width = 512
layers = 12
heads = 8

[distill]                        # only for "few_step", written by `flow3d train distill`
from_run = "runs/m3-image-to-3d" # the finished run of the teacher
generator = "photo_flow"         # dense_flow | vecset_flow | photo_flow: the teacher's generator
paths = 2000                     # walks of the teacher to learn from
teacher_steps = 24               # steps of each walk, a multiple of sample.steps

[finetune]                       # only for "lora_flow", written by `flow3d train finetune`
from_run = "runs/m2-vector-sets" # the finished run to start from, or "reused:triposg"
rank = 8                         # how large the small extra matrices are
scale = 1.0                      # how strongly they count. 0 gives back the old model

[decoder]
name = "simple"                  # simple | clean_mesh | splats
faces = 20000                    # triangles in the finished mesh, for "clean_mesh"
texture = 1024                   # pixels per side of its pictures

[reporter]
name = "simple"                  # simple | full

[condition]
image_encoder = "reused:dinov2-small"   # or "reused:dinov2-base", "scratch:tiny", or "none"
drop_rate = 0.1                  # needed for guidance

[train]
stage = "generator"              # autoencoder | generator | structure_autoencoder |
                                 # structure_generator | material_generator | splats
steps = 100000
autoencoder_steps = 0            # 0 means: the same as steps
structure_steps = 0              # for the structure generator. 0 means: the same as steps
material_steps = 0               # for the material generator. 0 means: the same as steps
structure_batch = 0              # for the structure generator. 0 means: the same as batch_size
max_minutes = 720                # stops and saves here, even when steps are left
batch_size = 32
accumulate = 1                   # batches to add up before the network changes
save_every_minutes = 15
overfit_first = true             # prove the model can learn one tiny batch

[optim]
name = "adamw"                   # adamw | muon
lr = 1e-4
weight_decay = 0.01
warmup_steps = 50                # steps until the full learning rate is reached

[speed]
precision = "bf16"               # fp32 | bf16 | fp16 (for cards from before 2020)
compile = true
grad_checkpointing = false

[sample]
steps = 25
guidance = 3.0
count = 16                       # shapes to make for the report
```

## Rules

- Unknown names and wrong types are errors.
- `run.seed` is required. The final settings are saved beside every checkpoint.
- `reused:` parts must be listed in `flow3d/components.toml`.
- `predict = "clean"` still computes the loss on velocity, so results can be compared.
- `save_every_minutes` must be 15 or less.
- `width` must divide evenly by `heads`, in both `[generator]` and `[structure]`.
- `photo_flow` needs an image encoder. Every other generator so far must have `"none"`.
- `[structure]` is required for `two_stage` and `three_stage`, and an error otherwise. `structure.from_run` names a finished run whose structure models are taken over instead of trained.
- `[distill]` is required for `few_step`, and an error otherwise. The student copies the form of its teacher, so staged generators cannot be teachers yet.
- `[finetune]` is required for `lora_flow`, and an error otherwise. Only the extra matrices are trained and saved, so `from_run` must stay where it is. Generators with several stages cannot be fine-tuned yet.
- `three_stage` needs `autoencoder.name = "materials"`.
- `generator.pack` may be 2 only for `two_stage` and `three_stage`.
- For sources that read a pack, `data.categories` chooses groups of the pack. An unknown group is an error. Empty means all.
- `data.source` and the `name` in `[autoencoder]`, `[generator]`, `[decoder]` and `[reporter]` pick the five pipeline stages. All names in the lists above work now. An unknown name is an error with a suggestion.
- A smoke file must not need a download or a GPU.
- Only `train.max_minutes`, `train.save_every_minutes` and `train.stage` may change when a run is resumed. Any other change would make the result impossible to repeat.
- The numbers above show the format. They are not tuned values.
