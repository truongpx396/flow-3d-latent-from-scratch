# Contract: Pipeline Stages and 3D Conventions

The growing project (FR-007 to FR-010) works because every chapter follows the same small interfaces.

## 3D conventions

| Topic | Rule |
|---|---|
| Axes | Right-handed. `+Y` is up. The object's front faces `+Z`. Same as the glTF file format. |
| Size | Centered at the origin. The longest side is exactly 1, so everything fits in `[-0.5, 0.5]³`. |
| Faces | Counter-clockwise when seen from outside |
| Distance field | Negative inside, zero on the surface, positive outside |
| Grids | Indexed `[x, y, z]`. Values sit at cell centers. |
| Sparse cells | Integer coordinates `(batch, x, y, z)`, sorted, no duplicates |
| Colors | Linear values in `[0, 1]` inside the code. Convert to sRGB only when saving. |
| Flow time | `t = 0` is noise, `t = 1` is data, velocity is `data − noise` |

Convert other conventions only when reading or writing files. An "L"-shaped test object MUST survive every conversion unchanged.

## Stage interfaces

```text
ShapeSource  .items(split)            -> examples with a shape, optional images and a data card id
             .meshes(split)           -> the same shapes as meshes (only for sources that render photos)
Autoencoder  .encode(shape)           -> Latent
             .decode(latent)          -> Field
             .loss(shape)             -> one number (only when it learns)
Generator    .loss(latent, condition) -> one number
             .sample(condition, seed, count) -> Latent
             .progress                -> set by the training: how much of it is done, 0 to 1
             .parts()                 -> the models to train, in order: (stage name, model, loss). Most have one
             .middle                  -> the rough structure of the last samples, or nothing
Decoder      .export(field, path)     -> a mesh or splat file, with `.suffix` as its ending
             .facts                   -> what the last export did
             .pictures(shapes)        -> what it learns from, made once (only when `.trainable`)
             .loss(latent, shapes, pictures) -> one number (only when `.trainable`)
Reporter     .report(run)             -> report.json and an image sheet
```

| Data passed between stages | Holds |
|---|---|
| `Shape` | A distance grid, plus named extras for each shape: `surface_points`, `surface_normals`, `sharp_points`, `query_points`, `query_distance`, `views` |
| `Latent` | `tokens`, plus optional `coords` (cells) and `mask` (real or padding), and the `mean` and `std` used to normalize |
| `Field` | A way to read distance, and optionally materials, at any point. Also its grid size. Shapes from sparse tokens carry them in `extra` (`tokens`, `coords`, `mask`), for decoders that start from the latent |

The two-stage capstone generator is still one `Generator`. It runs structure and detail inside `.sample()`, and keeps the middle result in `.middle` for viewing. The pipeline trains its `.parts()` one after another, each with its own checkpoint. The last part is always called `generator`. `three_stage` adds a material stage in the same way.

A trainable decoder has its own stage, named like the decoder. The pipeline trains it right after the autoencoder, because it needs only the latents.

## Rules

- A settings file picks each stage by name, for example `autoencoder.name = "vecset"`.
- A stage MUST NOT import another stage's code. Stages share only `Latent` and `Field`.
- Every stage MUST pass the shared checks in `tests/pipeline/`: shapes, conventions, saving, loading and a repeatable seed.
- Swapping one stage MUST NOT require code changes in another.
- The `simple` version of every stage MUST keep working in every release.

## Which chapter provides what

| Stage | `simple` (first release) | Better versions |
|---|---|---|
| ShapeSource | Formula shapes, and `toy_furniture` from release 2 | `mesh_folder` (03), `pack` (03), `bands` (13), `painted_furniture` and `painted_bands` (15) |
| Autoencoder | Block averaging | `dense` (06), `vecset` (09), `sparse` (13), `materials` (15) |
| Generator | Tiny grid model (00) | `dense_flow` (07), `vecset_flow` (10), `photo_flow` (11), `two_stage` (14), `three_stage` (15), `few_step` (19) |
| Decoder | Marching cubes | `clean_mesh` (16), `splats` (17) |
| Reporter | Loss and image sheet | `full` (18) |
